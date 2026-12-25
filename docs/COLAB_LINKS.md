# Google Colab Notebooks

| Notebook | Use it for | Open |
|---|---|---|
| `chrono_membench_colab.ipynb` | Chrono training: LoRA, Route-SAE, temporal dropout, temporal purity | [Open](https://colab.research.google.com/github/StanchPillow55/Algoverse---Chrono-MemBench/blob/main/notebooks/chrono_membench_colab.ipynb) |
| `standard_training_colab.ipynb` | Plain LoRA training, as a baseline | [Open](https://colab.research.google.com/github/StanchPillow55/Algoverse---Chrono-MemBench/blob/main/notebooks/standard_training_colab.ipynb) |
| `01_quickstart.ipynb` | ChronoSAE demo on synthetic data; needs a clone, so run the first install cell of either notebook above | [Open](https://colab.research.google.com/github/StanchPillow55/Algoverse---Chrono-MemBench/blob/main/notebooks/01_quickstart.ipynb) |

Before running the training notebooks:

1. Choose **Runtime > Change runtime type > GPU**.
2. Accept the model licence on Hugging Face ([Gemma-2B](https://huggingface.co/google/gemma-2b), [Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)); the notebook asks you to log in.
3. Start with the default 100 steps, then raise `MAX_STEPS`.

If an import fails with a `flash_attn` error, see [COLAB_FLASH_ATTENTION_FIX.md](COLAB_FLASH_ATTENTION_FIX.md). The training options are described in [CHRONO_TRAINING_README.md](CHRONO_TRAINING_README.md).
