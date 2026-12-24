"""
Chrono-MemBench training: a language model with a Route-SAE beside it.

On top of the language modelling loss this adds
- a Route-SAE trained on the model's final hidden states,
- temporal dropout on the SAE's features, on a schedule,
- a feature alignment loss that keeps attention spread over many positions,
- temporal purity and feature births, measured on a fixed set of probe texts.
"""

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import Trainer, set_seed

from ..chrono_sae.analysis import feature_births, temporal_purity
from ..chrono_sae.models.route_sae import RouteSAE
from .lm import ModelManager, load_config, load_datasets, training_arguments
from .schedulers import TemporalDropoutScheduler

logger = logging.getLogger(__name__)


@dataclass
class ChronoConfig:
    """Chrono settings. `from_config` reads them from the YAML `chrono:` section."""

    temporal_dropout_enabled: bool = True
    temporal_dropout_rate: float = 0.2
    temporal_dropout_schedule: str = "linear"
    temporal_dropout_min_rate: float = 0.0

    sae_enabled: bool = True
    sae_latent_dim: int = 2048
    sae_sparsity_weight: float = 0.1
    sae_reconstruction_weight: float = 1.0
    sae_loss_weight: float = 0.1

    feature_alignment_enabled: bool = True
    feature_alignment_weight: float = 0.05

    compute_temporal_purity: bool = True
    similarity_threshold: float = 0.8
    window_size: int = 3
    probe_samples: int = 4

    max_checkpoints: int = 10

    wandb_enabled: bool = False
    wandb_project: str = "chrono-membench"
    wandb_entity: Optional[str] = None

    @classmethod
    def from_config(cls, config: Dict[str, Any], **overrides) -> "ChronoConfig":
        chrono = config.get("chrono", {})
        dropout = chrono.get("temporal_dropout", {})
        sae = chrono.get("route_sae", {})
        alignment = chrono.get("feature_alignment", {})
        purity = chrono.get("temporal_purity", {})
        monitoring = chrono.get("monitoring", {})
        wandb_on = config.get("environment", {}).get("logging", {}).get("wandb", False)
        values = {
            "temporal_dropout_enabled": dropout.get("enabled"),
            "temporal_dropout_rate": dropout.get("initial_rate"),
            "temporal_dropout_schedule": dropout.get("schedule"),
            "temporal_dropout_min_rate": dropout.get("min_rate"),
            "sae_enabled": sae.get("enabled"),
            "sae_latent_dim": sae.get("latent_dim"),
            "sae_sparsity_weight": sae.get("sparsity_weight"),
            "sae_reconstruction_weight": sae.get("reconstruction_weight"),
            "feature_alignment_enabled": alignment.get("enabled"),
            "feature_alignment_weight": alignment.get("weight"),
            "compute_temporal_purity": purity.get("enabled"),
            "similarity_threshold": purity.get("similarity_threshold"),
            "window_size": purity.get("window_size"),
            "max_checkpoints": chrono.get("checkpointing", {}).get("max_checkpoints"),
            "wandb_enabled": bool(wandb_on and monitoring.get("dashboard_enabled", True)),
            "wandb_project": monitoring.get("wandb_project"),
            "wandb_entity": monitoring.get("wandb_entity"),
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = (set(values) | set(overrides)) - known
        if unknown:
            raise TypeError(f"unknown chrono settings: {sorted(unknown)}")
        return cls(**{k: v for k, v in values.items() if v is not None})


class ChronoTrainer(Trainer):
    """Trainer that trains the Route-SAE and tracks its features."""

    def __init__(self, chrono_config: ChronoConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chrono_config = chrono_config
        # compute_loss returns a plain mean, so Trainer must divide it by the
        # number of accumulation steps itself.
        self.model_accepts_loss_kwargs = False
        self.dropout_schedule = TemporalDropoutScheduler(
            chrono_config.temporal_dropout_rate if chrono_config.temporal_dropout_enabled else 0.0,
            self.args.max_steps,
            chrono_config.temporal_dropout_schedule,
            chrono_config.temporal_dropout_min_rate,
        )
        self.sae = None
        if chrono_config.sae_enabled:
            device = next(self.model.parameters()).device
            self.sae = RouteSAE(self.model.config.hidden_size, chrono_config.sae_latent_dim).to(device)
        self.temporal_purity_scores: List[float] = []
        self.feature_birth_events: List[Dict[str, Any]] = []
        self.snapshots: List[torch.Tensor] = []
        self._chrono_logs: Dict[str, float] = {}

    def create_optimizer(self, *args, **kwargs):
        """Train the SAE with the model's optimizer, at a tenth of its learning rate."""
        is_new = self.optimizer is None
        super().create_optimizer(*args, **kwargs)
        if is_new and self.sae is not None:
            self.optimizer.add_param_group(
                {"params": list(self.sae.parameters()), "lr": self.args.learning_rate * 0.1, "weight_decay": 0.0}
            )
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Language modelling loss, plus the chrono losses while training."""
        if not model.training:  # keep evaluation loss comparable with a plain model
            outputs = model(**inputs)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        config = self.chrono_config
        outputs = model(
            **inputs,
            output_hidden_states=self.sae is not None,
            output_attentions=config.feature_alignment_enabled,
        )
        loss = outputs.loss
        logs = {"lm_loss": loss.item()}

        if self.sae is not None:
            # Padding carries no features, so it is left out.
            hidden = outputs.hidden_states[-1][inputs["attention_mask"].bool()].float()
            reconstruction, latent = self.sae(hidden)
            reconstruction_loss = F.mse_loss(reconstruction, hidden)
            sparsity_loss = latent.abs().mean()
            sae_loss = (
                config.sae_reconstruction_weight * reconstruction_loss
                + config.sae_sparsity_weight * sparsity_loss
            )
            loss = loss + config.sae_loss_weight * sae_loss
            logs["sae_reconstruction_loss"] = reconstruction_loss.item()
            logs["sae_sparsity_loss"] = sparsity_loss.item()

        if config.feature_alignment_enabled:
            alignment_loss = self.feature_alignment_loss(outputs.attentions)
            loss = loss + config.feature_alignment_weight * alignment_loss
            logs["feature_alignment_loss"] = alignment_loss.item()

        self._chrono_logs = logs
        return (loss, outputs) if return_outputs else loss

    @staticmethod
    def feature_alignment_loss(attentions) -> torch.Tensor:
        """Squared distance of attention from an even spread, summed over layers.

        This is the config's "attention_diversity" alignment: minimising it
        discourages attention from collapsing onto a few positions.
        """
        if not attentions or any(a is None for a in attentions):
            raise ValueError("feature alignment needs attention weights; load the model with attn_implementation='eager'")
        return sum(F.mse_loss(a, a.mean(dim=-1, keepdim=True).expand_as(a)) for a in attentions)

    def training_step(self, model, inputs, *args, **kwargs):
        rate = self.dropout_schedule.get_dropout_rate(self.state.global_step)
        if self.sae is not None:
            self.sae.train()
            self.sae.set_dropout_rate(rate)
        loss = super().training_step(model, inputs, *args, **kwargs)
        self._chrono_logs["temporal_dropout_rate"] = rate
        return loss

    def log(self, logs: Dict[str, float], *args, **kwargs) -> None:
        if "loss" in logs:
            logs = {**logs, **self._chrono_logs}
        super().log(logs, *args, **kwargs)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        results = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        extra = {}
        if f"{metric_key_prefix}_loss" in results:
            extra[f"{metric_key_prefix}_perplexity"] = float(
                torch.exp(torch.tensor(results[f"{metric_key_prefix}_loss"]))
            )
        if self.sae is not None and self.chrono_config.compute_temporal_purity:
            extra.update({f"{metric_key_prefix}_{k}": v for k, v in self.track_features().items()})
        self.log(extra)
        results.update(extra)
        return results

    def track_features(self) -> Dict[str, float]:
        """Take a feature snapshot and compare it with earlier ones."""
        self.snapshots.append(self.feature_snapshot())
        self.snapshots = self.snapshots[-max(self.chrono_config.window_size, 2):]
        scores = temporal_purity(
            self.snapshots, self.chrono_config.window_size, self.chrono_config.similarity_threshold
        )
        births = []
        if len(self.snapshots) > 1:
            self.temporal_purity_scores.append(scores["temporal_purity"])
            births = feature_births(self.snapshots[-2], self.snapshots[-1])
            self.feature_birth_events.append(
                {"step": self.state.global_step, "count": len(births), "features": births}
            )
        return {**scores, "feature_births": len(births)}

    @torch.no_grad()
    def feature_snapshot(self) -> torch.Tensor:
        """SAE activations on the first few validation texts, as [tokens, features]."""
        was_training = self.model.training
        self.model.eval()
        device = next(self.model.parameters()).device
        parts = []
        for index in range(min(self.chrono_config.probe_samples, len(self.eval_dataset))):
            sample = self.eval_dataset[index]
            mask = sample["attention_mask"].bool()
            ids = sample["input_ids"][mask][None].to(device)
            hidden = self.model(input_ids=ids, output_hidden_states=True).hidden_states[-1][0]
            parts.append(self.sae.encode(hidden.float()).cpu())
        self.model.train(was_training)
        return torch.cat(parts)

    def chrono_state(self) -> Dict[str, Any]:
        return {
            "step": self.state.global_step,
            "temporal_purity_scores": self.temporal_purity_scores,
            "feature_birth_events": self.feature_birth_events,
        }

    def save_model(self, output_dir=None, _internal_call=False):
        """Save the SAE and feature metrics next to every model checkpoint."""
        super().save_model(output_dir, _internal_call)
        folder = Path(output_dir or self.args.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        if self.sae is not None:
            torch.save(self.sae.state_dict(), folder / "sae.pt")
        if self.snapshots:
            torch.save(self.snapshots[-1], folder / "features.pt")
        (folder / "temporal_metrics.json").write_text(json.dumps(self.chrono_state(), indent=2))


class ChronoMemBenchTrainer:
    """Runs a whole Chrono-MemBench experiment from a YAML config."""

    def __init__(self, config_path: str, output_dir: str, chrono_config: Optional[ChronoConfig] = None, base_path: str = ""):
        self.config = load_config(config_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.chrono_config = chrono_config or ChronoConfig.from_config(self.config)
        self.base_path = base_path

    def train(self) -> ChronoTrainer:
        log_handler = logging.FileHandler(self.output_dir / "chrono_training.log")
        log_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        root = logging.getLogger("algoverse")
        root.addHandler(log_handler)
        root.setLevel(logging.INFO)
        try:
            return self._train()
        finally:
            root.removeHandler(log_handler)
            log_handler.close()

    def _train(self) -> ChronoTrainer:
        config, chrono = self.config, self.chrono_config
        set_seed(config.get("experiment", {}).get("seed", 42))

        manager = ModelManager(config)
        # Only the eager implementation returns attention weights.
        attention = {"attn_implementation": "eager"} if chrono.feature_alignment_enabled else {}
        model, tokenizer = manager.load_model_and_tokenizer(**attention)
        model = manager.setup_lora(model, config["training"])
        train_data, val_data = load_datasets(config, tokenizer, self.base_path)
        logger.info("Data: %d training and %d validation texts", len(train_data), len(val_data))

        args = training_arguments(
            config, str(self.output_dir), save_total_limit=chrono.max_checkpoints, prediction_loss_only=True
        )
        if chrono.wandb_enabled:
            import wandb

            wandb.init(project=chrono.wandb_project, entity=chrono.wandb_entity, config=asdict(chrono))
            args.report_to = [*args.report_to, "wandb"]

        trainer = ChronoTrainer(
            chrono_config=chrono,
            model=model,
            args=args,
            train_dataset=train_data,
            eval_dataset=val_data,
            processing_class=tokenizer,
        )
        started = time.time()
        logger.info("Starting training for %d steps", args.max_steps)
        trainer.train()
        trainer.save_model(str(self.output_dir / "final_checkpoint"))
        self.write_report(trainer, time.time() - started)
        return trainer

    def write_report(self, trainer: ChronoTrainer, seconds: float) -> Path:
        scores = trainer.temporal_purity_scores
        report = {
            "experiment_info": {
                "model_type": self.config["model"]["type"],
                "total_steps": trainer.state.global_step,
                "training_seconds": round(seconds, 1),
                "datasets_used": list(self.config["dataset"]["mixing_ratios"]),
                "dataset_mixing_ratios": self.config["dataset"]["mixing_ratios"],
            },
            "chrono_metrics": {
                "temporal_purity_scores": scores,
                "final_temporal_purity": scores[-1] if scores else None,
                "feature_birth_events": trainer.feature_birth_events,
            },
            "training_config": asdict(self.chrono_config),
        }
        path = self.output_dir / "evaluation_report.json"
        path.write_text(json.dumps(report, indent=2))
        logger.info("Report saved to %s", path)
        return path


def add_chrono_arguments(parser: argparse.ArgumentParser) -> None:
    """Options that override the config's `chrono:` section."""
    toggle = argparse.BooleanOptionalAction
    parser.add_argument("--sae_enabled", action=toggle, default=None, help="Train the Route-SAE")
    parser.add_argument("--feature_alignment_enabled", action=toggle, default=None, help="Add the alignment loss")
    parser.add_argument("--temporal_dropout_rate", type=float, help="Initial temporal dropout rate")
    parser.add_argument("--wandb_project", help="Log to this WandB project (needs `wandb login`)")
    parser.add_argument("--base_path", default="", help="Folder that dataset paths are relative to")


def run_from_args(args: argparse.Namespace) -> ChronoTrainer:
    chrono_config = ChronoConfig.from_config(
        load_config(args.config),
        sae_enabled=args.sae_enabled,
        feature_alignment_enabled=args.feature_alignment_enabled,
        temporal_dropout_rate=args.temporal_dropout_rate,
        **({"wandb_project": args.wandb_project, "wandb_enabled": True} if args.wandb_project else {}),
    )
    return ChronoMemBenchTrainer(args.config, args.output_dir, chrono_config, args.base_path).train()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chrono-MemBench training")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--output_dir", default="outputs/chrono", help="Output directory")
    add_chrono_arguments(parser)
    logging.basicConfig(level=logging.INFO)
    run_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    main()
