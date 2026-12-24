# Chrono-MemBench Notebooks

| Notebook | What it does | Needs |
|---|---|---|
| [`01_quickstart.ipynb`](01_quickstart.ipynb) | Trains a small ChronoSAE on synthetic data and plots the six dials | CPU is enough |
| [`chrono_membench_colab.ipynb`](chrono_membench_colab.ipynb) | Trains Gemma-2B with chrono features and plots temporal purity | GPU, Hugging Face login |
| [`standard_training_colab.ipynb`](standard_training_colab.ipynb) | Trains Gemma-2B with plain LoRA | GPU, Hugging Face login |

Links that open them in Colab are in [docs/COLAB_LINKS.md](../docs/COLAB_LINKS.md).

To run them locally:

```bash
git clone https://github.com/StanchPillow55/Algoverse---Chrono-MemBench.git
cd Algoverse---Chrono-MemBench
pip install -e ".[jupyter]"
jupyter notebook notebooks/
```

In the two training notebooks, skip the cells tagged `colab` (clone, login, download and Drive) and start Jupyter's working directory at the repository root.
