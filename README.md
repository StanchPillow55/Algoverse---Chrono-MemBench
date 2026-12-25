# Chrono-MemBench

🧠 **A Two-Phase Framework for Tracking and Steering Memory Features in Large Language Models**

![Version](https://img.shields.io/badge/version-0.2.0--chrono-blue)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.5%2B-orange)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/StanchPillow55/Algoverse---Chrono-MemBench/blob/main/notebooks/chrono_membench_colab.ipynb)

## 🚀 Quick Start

### Option 1: Google Colab
Open [`notebooks/chrono_membench_colab.ipynb`](notebooks/chrono_membench_colab.ipynb) with the badge above and pick a GPU runtime. Gemma-2B is gated, so you need a Hugging Face account that has accepted its licence.

### Option 2: Local training
```bash
git clone https://github.com/StanchPillow55/Algoverse---Chrono-MemBench.git
cd Algoverse---Chrono-MemBench
pip install -e .

# Get training data (or put your own JSONL files in data/raw)
python scripts/download_datasets.py --max_samples 2000

# Train Gemma-2B with chrono features
python training/train.py --config configs/chrono_membench.yaml

# The same on Apple Silicon, with settings for MPS
python scripts/train_macos.py --config configs/chrono_membench.yaml
```

### Option 3: Try it without a model or data
[`notebooks/01_quickstart.ipynb`](notebooks/01_quickstart.ipynb) and the command below train a standalone ChronoSAE on synthetic activations, on a CPU, in seconds:
```bash
python training/train.py configs/pythia70m.yml
```

## 🎯 Features

- **🔄 Temporal dropout** on SAE features, with a linear, cosine or constant schedule
- **🧠 Route-SAE**: a sparse autoencoder trained on the language model's final hidden states
- **📊 Feature alignment loss** that keeps attention spread over many positions
- **📈 Temporal purity and feature births**: how much each SAE feature changes between evaluations, on fixed probe texts
- **🎛️ Feature steering**: push hidden states along a feature's direction (`steer_features`)
- **🧪 MemBench-X**: synthetic memory benchmarks for recall, order, long context and interference (`chrono-cli evaluate-memory MODEL`)
- **🌐 Monitoring**: TensorBoard, and WandB if you turn it on
- **💻 Platforms**: CPU, macOS (MPS), Linux (CUDA) and Google Colab

## 📂 Project Structure

```
chrono-membench/
├── 📖 docs/                    # Documentation and guides
├── 📓 notebooks/               # Jupyter notebooks
│   ├── 01_quickstart.ipynb   # ChronoSAE demo on synthetic data
│   ├── chrono_membench_colab.ipynb      # Chrono training on Colab
│   └── standard_training_colab.ipynb    # Plain LoRA baseline on Colab
├── ⚙️  configs/                # Training configurations
├── 🧠 src/algoverse/chrono/    # Source code
│   ├── chrono_sae/            # ChronoSAE implementation
│   ├── membench_x/            # Memory benchmarks and metric hooks
│   ├── training/              # Language model training
│   └── cli.py                 # chrono-cli
├── 🚂 training/                # Main training scripts
│   ├── train.py               # Entry point for both kinds of training
│   └── loop.py                # Training loop for the standalone ChronoSAE
├── 🧪 tests/                   # Test suite
│   ├── smoke/                 # Smoke tests
│   ├── unit/                  # Unit tests
│   └── integration/           # Integration tests
├── 🔧 scripts/                # Utility scripts
├── 📦 legacy/                 # Legacy code (archived)
└── 📋 requirements.txt        # Dependencies
```

## 💾 Datasets

| Dataset | Size | Samples | Description |
|---------|------|---------|-------------|
| FineWeb-Edu | 254 MB | 50,000 | Educational web content |
| WikiText-103 | 5.9 MB | 20,000 | Wikipedia articles |
| Orca Math | 24 MB | 25,000 | Mathematical reasoning |
| BookCorpus | 1.0 MB | 15,000 | Book text |
| **Total** | **285 MB** | **110,000** | Mixed educational datasets |

The data is not in this repository. `scripts/download_datasets.py` fetches subsets of these sizes from Hugging Face; sizes were recorded in July 2025.

## 🤖 Supported Models

- **Gemma-2B** (`configs/gemma_2b.yaml`, `configs/chrono_membench.yaml`)
- **Llama-3-8B** (`configs/llama_3_8b.yaml`)

Any Hugging Face causal language model works if you add its path under `model.paths` in a config.

## 📚 Documentation

All documentation is in the [`docs/`](docs/) directory:

- **[Setup Guide](docs/TRAINING_README.md)** - Complete installation and setup
- **[Chrono Training](docs/CHRONO_TRAINING_README.md)** - Advanced features and usage
- **[Dataset Analysis](docs/DATASET_WANDB_ANALYSIS.md)** - Data sizes and what gets logged
- **[Colab Setup](docs/COLAB_LINKS.md)** - Google Colab instructions

## 🛠️ Development

```bash
pip install -e ".[dev]"

# Run all tests (offline, on a tiny random model)
pytest -q

# Run smoke tests only
pytest tests/smoke/

# Run unit tests only
pytest tests/unit/

# Check macOS setup
python scripts/train_macos.py --check_only

# Find orphaned files
python scripts/find_orphans.py

# Test configuration files
python scripts/test_config_fix.py
```

## 📊 Monitoring

- **TensorBoard**: on by default; logs are written to the output folder.
- **WandB**: `pip install -e ".[monitoring]"`, run `wandb login`, then pass `--wandb_project NAME` to `chrono-cli` or set `environment.logging.wandb: true`.

## ⚠️ Current Limits

- No experiment results are published here. The pipeline is tested end to end on a tiny random model only; full runs on Gemma-2B or Llama-3-8B, CUDA mixed precision and the Colab-only notebook cells have not been re-verified.
- The standalone ChronoSAE trains on synthetic activations.
- The MemBench-X tasks are small synthetic checks, not a validated benchmark.

## 🤝 Contributing

We welcome contributions! Please follow this workflow:

1. **Fork and Clone**: Fork the repository and clone your fork
2. **Create Branch**: Create a feature branch from `main`
3. **Make Changes**: Implement your changes following existing patterns
4. **Test**: Run the full test suite:
   ```bash
   pytest -q                    # All tests
   pytest tests/smoke/          # Quick smoke tests
   pytest tests/unit/           # Unit tests
   ```
5. **Documentation**: Update relevant documentation in `docs/`
6. **Commit**: Use clear, descriptive commit messages
7. **Push**: Push to your fork and create a pull request

### Development Guidelines
- Follow existing code style and patterns
- Add tests for new functionality
- Update documentation for user-facing changes
- Check for orphaned files with `python scripts/find_orphans.py`

## 📄 License

No license has been chosen yet. The code has more than one author, so all of them need to agree on one. Until then, please ask before reusing it.
