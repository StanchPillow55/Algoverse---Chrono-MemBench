"""Language model loading and standard (non-chrono) fine-tuning for Gemma-2B and Llama-3-8B."""

import argparse
import copy
import logging
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from .data_loader import DatasetConfig, create_data_loaders

logger = logging.getLogger(__name__)


def merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Merge nested sections; values in `override` win."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML config on top of `training_base.yaml` from the same folder, if there is one."""
    path = Path(config_path)
    config = yaml.safe_load(path.read_text())
    base_path = path.parent / "training_base.yaml"
    if base_path.exists() and base_path.resolve() != path.resolve():
        base = yaml.safe_load(base_path.read_text())
        # A config's own mix replaces the base mix instead of adding to it.
        if "mixing_ratios" in config.get("dataset", {}):
            base["dataset"].pop("mixing_ratios", None)
        config = merge_config(base, config)
    return config


class ModelManager:
    """Loads a model and tokenizer from a local folder or the Hugging Face Hub."""

    def __init__(self, config: Dict[str, Any]):
        self.model_config = config["model"]
        self.model_type = self.model_config["type"]
        self.model_source = self.model_config["source"]

    def get_model_path(self) -> str:
        paths = self.model_config["paths"]
        if self.model_type not in paths:
            raise ValueError(f"model.paths has no entry for {self.model_type!r}")
        return paths[self.model_type][self.model_source]

    def load_model_and_tokenizer(self, **model_kwargs) -> tuple:
        model_path = self.get_model_path()
        logger.info("Loading %s from %s (source: %s)", self.model_type, model_path, self.model_source)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # Half precision only pays off on CUDA; CPU and MPS train in float32.
        on_cuda = torch.cuda.is_available()
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if on_cuda else torch.float32,
            device_map="auto" if on_cuda else None,
            **model_kwargs,
        )
        return model, tokenizer

    def setup_lora(self, model, training_config: Dict[str, Any]):
        if training_config["training_type"] != "lora":
            return model
        lora = training_config["lora"]
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
            bias="none",
        ))
        model.print_trainable_parameters()
        return model


def load_datasets(config: Dict[str, Any], tokenizer, base_path: str = "") -> tuple:
    """Return (train, validation) datasets mixed as the config asks."""
    data = config["dataset"]
    train_loader, val_loader = create_data_loaders(
        DatasetConfig(
            sources=data["sources"],
            mixing_ratios=data["mixing_ratios"],
            max_length=data["max_length"],
            train_split=data["train_split"],
            val_split=data["val_split"],
            shuffle=data["shuffle"],
        ),
        tokenizer,
        batch_size=config["training"]["batch_size"],
        num_workers=0,
        base_path=base_path,
    )
    validation = val_loader.dataset
    validation.data = validation.data[: config["evaluation"]["eval_dataset_size"]]
    return train_loader.dataset, validation


def training_arguments(config: Dict[str, Any], output_dir: str, save_total_limit: int = 3, **extra) -> TrainingArguments:
    """Translate the YAML config into transformers TrainingArguments."""
    training, environment = config["training"], config["environment"]
    precision = environment["mixed_precision"] if torch.cuda.is_available() else "no"
    options = dict(
        output_dir=output_dir,
        max_steps=training["max_steps"],
        per_device_train_batch_size=training["batch_size"],
        per_device_eval_batch_size=training["batch_size"],
        gradient_accumulation_steps=training["gradient_accumulation_steps"],
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        max_grad_norm=float(training["max_grad_norm"]),
        warmup_steps=training["warmup_steps"],
        lr_scheduler_type=training["scheduler"],
        eval_strategy="steps",
        eval_steps=training["eval_steps"],
        save_strategy="steps",
        save_steps=training["save_steps"],
        save_total_limit=save_total_limit,
        logging_steps=min(50, training["eval_steps"]),
        report_to=["tensorboard"] if environment["logging"]["tensorboard"] else [],
        fp16=precision == "fp16",
        bf16=precision == "bf16",
        dataloader_num_workers=environment["dataloader_num_workers"],
        dataloader_pin_memory=environment["pin_memory"],
        remove_unused_columns=False,
        use_cpu=environment.get("device") == "cpu",  # otherwise CUDA or MPS is used if present
    )
    options.update(extra)
    return TrainingArguments(**options)


def standard_train(config_path: str, output_dir: str = "outputs", base_path: str = "") -> Trainer:
    """Fine-tune without chrono features."""
    config = load_config(config_path)
    set_seed(42)
    manager = ModelManager(config)
    model, tokenizer = manager.load_model_and_tokenizer()
    model = manager.setup_lora(model, config["training"])
    train_data, val_data = load_datasets(config, tokenizer, base_path)
    trainer = Trainer(
        model=model,
        args=training_arguments(config, output_dir),
        train_dataset=train_data,
        eval_dataset=val_data,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model()
    logger.info("Model saved to %s", output_dir)
    return trainer


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train language models")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--output_dir", default="outputs", help="Output directory for model and logs")
    parser.add_argument("--base_path", default="", help="Folder that dataset paths are relative to")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    standard_train(args.config, args.output_dir, args.base_path)


if __name__ == "__main__":
    main()
