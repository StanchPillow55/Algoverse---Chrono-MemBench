# Training Guide

How to fine-tune Gemma-2B or Llama-3-8B on the project's datasets. For temporal dropout, Route-SAE and temporal purity, read this first and then [CHRONO_TRAINING_README.md](CHRONO_TRAINING_README.md).

## Setup

```bash
pip install -e .            # Python 3.12+
huggingface-cli login       # Gemma and Llama are gated: accept their licences first
```

A conda environment is also available: `python scripts/bootstrap_env.py`.

## Data

```bash
python scripts/download_datasets.py                      # up to 110,000 texts
python scripts/download_datasets.py --max_samples 2000   # quick trial
```

This writes JSONL files to `data/raw/`. A dataset that cannot be downloaded is skipped, and training uses the files that exist. To use your own data, put JSONL files with a `text` field (or `question` and `answer`) anywhere and list them:

```yaml
dataset:
  sources: ["data/raw/my_notes.jsonl"]
  mixing_ratios:
    my_notes: 1.0     # file name without .jsonl
```

## Train

```bash
# Plain LoRA fine-tuning
chrono-cli standard-train --config configs/gemma_2b.yaml --output_dir outputs/gemma_2b

# See all configs
chrono-cli list-configs
```

Or use `notebooks/standard_training_colab.ipynb` on Colab.

## Configuration

Every config is merged over `configs/training_base.yaml`, so it only needs the values it changes:

```yaml
model:
  type: "gemma-2b"
  source: "huggingface"            # or "local", which reads data/models/
training:
  batch_size: 4
  gradient_accumulation_steps: 8   # effective batch size = batch_size * this
  learning_rate: 5e-5
  max_steps: 1000
  training_type: "lora"            # anything else trains all weights
environment:
  mixed_precision: "fp16"          # used on CUDA only: "fp16", "bf16" or "no"
  device: "cpu"                    # forces CPU; otherwise CUDA or MPS is used if present
```

## Monitor and use the result

```bash
tensorboard --logdir outputs/gemma_2b
```

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained("outputs/gemma_2b")
tokenizer = AutoTokenizer.from_pretrained("outputs/gemma_2b")
inputs = tokenizer("The future of AI is", return_tensors="pt")
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=50)[0], skip_special_tokens=True))
```

## Troubleshooting

- **Out of memory**: lower `batch_size` and raise `gradient_accumulation_steps`, or lower `dataset.max_length`.
- **"No training data found"**: run the download script from the repository root, or pass `--base_path`.
- **Model will not load**: check `huggingface-cli whoami` and that you accepted the model's licence.
- **`flash_attn` import error on Colab**: see [COLAB_FLASH_ATTENTION_FIX.md](COLAB_FLASH_ATTENTION_FIX.md).

Memory use, speed and quality have not been measured for the full-size models, so no figures are given here.
