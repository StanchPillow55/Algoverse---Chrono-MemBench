"""End-to-end runs of the language model trainers on a tiny random Llama, offline and on CPU."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from algoverse.chrono import cli
from algoverse.chrono.chrono_sae.analysis import steer_features
from algoverse.chrono.chrono_sae.models import RouteSAE
from algoverse.chrono.membench_x.benchmarks import build_all
from algoverse.chrono.membench_x.evaluators import MemoryEvaluator
from algoverse.chrono.training.lm import ModelManager, load_config
from algoverse.chrono.training.orchestrator import ChronoConfig, ChronoMemBenchTrainer


@pytest.fixture
def workspace(tmp_path):
    """A tiny checkpoint, two datasets and a config shaped like configs/chrono_membench.yaml."""
    items = build_all(num_items=30)
    texts = [f"{i.context} {i.question} {i.choices[i.answer]}." for group in items.values() for i in group]
    vocab = {"<unk>": 0, "</s>": 1}
    for text in texts + ["Question", ":", "Answer"]:
        for word, _ in pre_tokenizers.Whitespace().pre_tokenize_str(text):
            vocab.setdefault(word, len(vocab))
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    model_dir = tmp_path / "model"
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", eos_token="</s>",
        model_input_names=["input_ids", "attention_mask"],
    ).save_pretrained(model_dir)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        bos_token_id=1, eos_token_id=1, pad_token_id=1,
    )).save_pretrained(model_dir)

    (tmp_path / "facts.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    (tmp_path / "qa.jsonl").write_text(
        "".join(json.dumps({"question": t, "answer": "jar"}) + "\n" for t in texts[:40]))

    config = load_config(str(ROOT / "configs" / "chrono_membench.yaml"))
    config["model"] = {"type": "tiny", "source": "local", "paths": {"tiny": {"local": str(model_dir)}}}
    config["dataset"].update(
        sources=["facts.jsonl", "qa.jsonl"], mixing_ratios={"facts": 0.7, "qa": 0.3}, max_length=48)
    config["training"].update(
        max_steps=6, eval_steps=2, save_steps=3, warmup_steps=0, batch_size=2,
        gradient_accumulation_steps=2, learning_rate=1e-2)
    config["training"]["lora"].update(r=4, alpha=8)
    config["environment"]["device"] = "cpu"
    config["evaluation"]["eval_dataset_size"] = 6
    config["chrono"]["route_sae"]["latent_dim"] = 64
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return tmp_path, path


def test_chrono_training_end_to_end(workspace):
    folder, config = workspace
    runner = ChronoMemBenchTrainer(str(config), str(folder / "out"), base_path=str(folder))
    assert runner.chrono_config.temporal_dropout_schedule == "cosine"
    assert not runner.chrono_config.wandb_enabled
    trainer = runner.train()
    out = folder / "out"

    report = json.loads((out / "evaluation_report.json").read_text())
    assert report["experiment_info"]["total_steps"] == 6
    # Three evaluations give two comparisons between consecutive snapshots.
    scores = report["chrono_metrics"]["temporal_purity_scores"]
    assert len(scores) == 2 and all(0 < s <= 1 + 1e-6 for s in scores)
    assert report["chrono_metrics"]["final_temporal_purity"] == scores[-1]

    history = [entry for entry in trainer.state.log_history if "sae_reconstruction_loss" in entry]
    assert history[-1]["sae_reconstruction_loss"] < history[0]["sae_reconstruction_loss"]
    assert history[-1]["temporal_dropout_rate"] < history[0]["temporal_dropout_rate"]
    assert any("eval_perplexity" in entry for entry in trainer.state.log_history)

    for name in ("checkpoint-3", "checkpoint-6", "final_checkpoint"):
        assert (out / name / "adapter_model.safetensors").exists()
        assert (out / name / "sae.pt").exists()
        assert (out / name / "temporal_metrics.json").exists()
    assert "Starting training" in (out / "chrono_training.log").read_text()


def test_accumulated_loss_is_divided_once(workspace):
    """Gradients must not grow with gradient_accumulation_steps."""
    folder, path = workspace
    config = yaml.safe_load(path.read_text())
    config["chrono"]["route_sae"]["enabled"] = False
    config["chrono"]["feature_alignment"]["enabled"] = False
    config["training"].update(max_steps=2, eval_steps=2, save_steps=2, learning_rate=0.0)
    losses = {}
    for accumulation in (1, 4):
        config["training"]["gradient_accumulation_steps"] = accumulation
        path.write_text(yaml.safe_dump(config))
        trainer = ChronoMemBenchTrainer(str(path), str(folder / f"out{accumulation}"), base_path=str(folder)).train()
        losses[accumulation] = next(e["train_loss"] for e in trainer.state.log_history if "train_loss" in e)
    assert losses[4] == pytest.approx(losses[1], rel=0.2)


def test_config_and_command_line_overrides():
    config = load_config(str(ROOT / "configs" / "chrono_membench.yaml"))
    chrono = ChronoConfig.from_config(config, sae_enabled=False, temporal_dropout_rate=0.4)
    assert (chrono.sae_enabled, chrono.temporal_dropout_rate) == (False, 0.4)
    assert (chrono.sae_latent_dim, chrono.window_size) == (2048, 3)
    with pytest.raises(TypeError):
        ChronoConfig.from_config(config, not_a_setting=1)


@pytest.mark.parametrize("name", ["gemma_2b.yaml", "llama_3_8b.yaml", "chrono_membench.yaml", "chrono_membench_t4_optimized.yaml"])
def test_shipped_configs_have_everything_the_trainer_reads(name):
    from algoverse.chrono.training.lm import training_arguments

    config = load_config(str(ROOT / "configs" / name))
    assert ModelManager(config).get_model_path()
    assert config["dataset"]["sources"] and "shuffle" in config["dataset"]
    assert training_arguments(config, "unused").learning_rate > 0


def test_cli_trains_analyzes_and_evaluates(workspace, capsys):
    folder, config = workspace
    out = str(folder / "cli")
    cli.main(["chrono-train", "--config", str(config), "--output_dir", out, "--base_path", str(folder), "--no-sae_enabled"])
    cli.main(["analyze-results", "--results_dir", out])
    assert "not measured" in capsys.readouterr().out  # no SAE, so no purity
    cli.main(["standard-train", "--config", str(config), "--output_dir", str(folder / "std"), "--base_path", str(folder)])
    assert (folder / "std" / "adapter_model.safetensors").exists()
    cli.main(["evaluate-memory", str(folder / "model"), "--num_items", "3"])
    assert "memory_interference" in capsys.readouterr().out


def test_missing_data_says_what_to_do(workspace):
    folder, config = workspace
    with pytest.raises(FileNotFoundError, match="download_datasets"):
        ChronoMemBenchTrainer(str(config), str(folder / "out"), base_path=str(folder / "nowhere")).train()


def test_memory_evaluator_recognises_a_model_that_knows_the_answers(workspace):
    folder, _ = workspace
    manager = ModelManager({"model": {"type": "t", "source": "local", "paths": {"t": {"local": str(folder / "model")}}}})
    model, tokenizer = manager.load_model_and_tokenizer()
    evaluator = MemoryEvaluator(model, tokenizer)
    results = evaluator.evaluate(num_items=5)
    assert all(0 <= r["accuracy"] <= 1 for r in results.values())

    evaluator.choice_score = lambda prompt, choice: float(f"got the {choice}." in prompt)
    assert evaluator.evaluate(["memory_interference"], num_items=5)["memory_interference"]["accuracy"] == 1.0


def test_readme_quick_start_command_reaches_the_trainer(workspace):
    folder, config = workspace
    data = yaml.safe_load(config.read_text())
    data["dataset"]["sources"] = [str(folder / s) for s in data["dataset"]["sources"]]
    data["training"].update(max_steps=2)
    data["environment"]["device"] = "auto"  # use MPS or CUDA where there is one
    config.write_text(yaml.safe_dump(data))
    result = subprocess.run(
        [sys.executable, str(ROOT / "training" / "train.py"), "--config", str(config), "--output_dir", str(folder / "qs")],
        capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr[-2000:]
    assert (folder / "qs" / "evaluation_report.json").exists()


@pytest.mark.parametrize("name,result", [
    ("chrono_membench_colab.ipynb", "evaluation_report.json"),
    ("standard_training_colab.ipynb", "adapter_model.safetensors"),
])
def test_colab_notebooks_run_outside_the_colab_only_cells(workspace, monkeypatch, name, result):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    folder, config = workspace
    monkeypatch.chdir(folder)
    settings = {
        "CONFIG": str(config), "RUN_NAME": "nb", "OUTPUT_DIR": str(folder / "nb"),
        "MAX_STEPS": 4, "BASE_PATH": str(folder),
    }
    scope = {}
    for cell in json.loads((ROOT / "notebooks" / name).read_text())["cells"]:
        tags = cell["metadata"].get("tags", [])
        if cell["cell_type"] != "code" or "colab" in tags:
            continue
        exec("".join(cell["source"]), scope)
        if "settings" in tags:
            assert (ROOT / scope["CONFIG"]).exists()
            assert set(settings) <= set(scope)
            scope.update(settings)
    assert (folder / "nb" / result).exists()


def test_quickstart_notebook_runs_against_the_real_model(monkeypatch, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    monkeypatch.chdir(ROOT)
    scope = {"display": print}
    for cell in json.loads((ROOT / "notebooks" / "01_quickstart.ipynb").read_text())["cells"]:
        if cell["cell_type"] == "code":
            source = [line for line in cell["source"] if not line.startswith("%")]
            exec("".join(source), scope)
    assert type(scope["model"]).__module__.endswith("chrono_sae.model")
    assert len(scope["metrics_history"]) == 10


def test_steering_changes_a_real_model_only_while_active(workspace):
    folder, _ = workspace
    model = LlamaForCausalLM.from_pretrained(folder / "model").eval()
    sae = RouteSAE(model.config.hidden_size, 16)
    ids = torch.tensor([[2, 3, 4]])
    with torch.no_grad():
        plain = model(ids).logits
        with steer_features(model.get_decoder(), sae, {3: 4.0}):
            steered = model(ids).logits
        direction = torch.nn.functional.normalize(sae.decoder.weight[:, 3], dim=0)
        torch.testing.assert_close(steered - plain, model.lm_head(4.0 * direction).expand_as(plain), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(model(ids).logits, plain)


def test_cli_create_config(monkeypatch, tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "chrono_membench.yaml").write_text((ROOT / "configs" / "chrono_membench.yaml").read_text())
    monkeypatch.chdir(tmp_path)
    cli.main(["create-config", "mine", "--model_type", "llama-3-8b", "--sae_latent_dim", "4096"])
    config = yaml.safe_load(Path("configs/mine.yaml").read_text())
    assert (config["model"]["type"], config["chrono"]["route_sae"]["latent_dim"]) == ("llama-3-8b", 4096)
