# Chrono-MemBench Architecture

## Overview

Chrono-MemBench is a comprehensive framework for tracking and steering memory features in Large Language Models (LLMs). The project is organized under the `algoverse.chrono` namespace, providing a clean separation of concerns across three main components.

## Directory Structure

```
chrono-membench/
├── src/algoverse/chrono/          # Main namespace package
│   ├── chrono_sae/                # Sparse Autoencoder components
│   ├── membench_x/                # Memory benchmarking tools  
│   └── training/                  # Training orchestration
├── tests/                         # Test suites
│   ├── smoke/                     # Basic functionality tests
│   ├── unit/                      # Component unit tests
│   └── integration/               # End-to-end tests
├── notebooks/                     # Research and analysis notebooks
├── scripts/                       # Utility and automation scripts
├── configs/                       # Configuration files
├── docs/                          # Documentation
└── legacy/                        # Deprecated code and notebooks
```

## Component Architecture

```mermaid
graph TB
    subgraph "Algoverse Namespace"
        subgraph "algoverse.chrono"
            SAE[chrono_sae]
            MBX[membench_x] 
            TRN[training]
        end
    end
    
    subgraph "Chrono-SAE Components"
        SAE --> Models[models/]
        SAE --> Analysis[analysis/]
    end
    
    subgraph "MemBench-X Components"
        MBX --> Benchmarks[benchmarks.py]
        MBX --> Metrics[metrics.py]
        MBX --> Evaluators[evaluators.py]
    end
    
    subgraph "Training Orchestration"
        TRN --> Orchestrator[orchestrator.py]
        TRN --> LM[lm.py]
        TRN --> Data[data_loader.py]
        TRN --> Schedulers[schedulers.py]
        TRN --> Optimizers[optimizers.py]
    end
    
    subgraph "External Interfaces"
        CLI[CLI Tools]
        API[Python API]
        Notebooks[Jupyter Notebooks]
    end
    
    CLI --> SAE
    CLI --> MBX
    CLI --> TRN
    
    API --> SAE
    API --> MBX
    API --> TRN
    
    Notebooks --> SAE
    Notebooks --> MBX
    Notebooks --> TRN
```

## Module Descriptions

### 1. `algoverse.chrono.chrono_sae`

Sparse autoencoders (SAEs) and tools to study their features.

- `model.py`: `ChronoSAE`, with a learned temporal gate and a loss on how much the gate changes over time
- `models/`: `RouteSAE`, the SAE trained next to a language model, and re-exports of `ChronoSAE`
- `analysis/`: temporal purity, feature births and feature steering
- `training/`, `utils/`, `config/`: empty, reserved

### 2. `algoverse.chrono.membench_x`

- `benchmarks.py`: synthetic multiple-choice items for recall, temporal order, long context and interference
- `evaluators.py`: `MemoryEvaluator`, which scores a causal language model by answer likelihood
- `metrics.py`: the six dials streamed during ChronoSAE training

### 3. `algoverse.chrono.training`

- `orchestrator.py`: a whole chrono experiment from one config
- `lm.py`: model loading, LoRA, config merging and standard fine-tuning
- `data_loader.py`: mixes JSONL datasets by ratio
- `schedulers.py`: temporal dropout schedule
- `optimizers.py`: Lion

### Entry points

- `chrono-cli` (`algoverse/chrono/cli.py`) and `chrono-train`
- `training/train.py`: trains a standalone ChronoSAE on synthetic activations if the config has `optimizers` and `system` sections, and a language model otherwise
- `scripts/train_macos.py`: the same language model training with settings for Apple Silicon

## Configuration

Language model configs are merged over `configs/training_base.yaml`. Command-line options win over the config file. `configs/platform_config.yaml` and the short `gtx1070-8g`, `colab-t4-16g`, `rtx6000-48g` and `common` files are not read by the trainers.

## Testing Strategy

The testing framework is organized into three tiers:

1. **Smoke Tests** (`tests/smoke/`): Basic functionality and import validation
2. **Unit Tests** (`tests/unit/`): Component-level testing with mocking
3. **Integration Tests** (`tests/integration/`): End-to-end workflow testing

## Development Workflow

```mermaid
graph LR
    Dev[Development] --> Test[Testing]
    Test --> CI[CI/CD]
    
    subgraph "Local Development"
        Code[Code Changes]
        Unit[Unit Tests]
        Smoke[Smoke Tests]
    end
    
    subgraph "CI Pipeline"
        Build[Install on Linux CPU]
        TestAll[Full Test Suite]
    end
    
    Code --> Unit
    Unit --> Smoke
    Smoke --> Build
    Build --> TestAll
```

## Environment Management

The project supports multiple deployment environments:

- **Development**: macOS with MPS
- **Training**: Linux with a CUDA GPU
- **CI**: Linux CPU, installed with pip

`scripts/bootstrap_env.py` detects the platform and creates a matching conda environment.

## Future Extensions

The namespace architecture supports future extensions:

- `algoverse.chrono.interpretability`: Model interpretability tools
- `algoverse.chrono.datasets`: Custom dataset management
- `algoverse.chrono.visualization`: Analysis and result visualization
- `algoverse.chrono.deployment`: Model deployment utilities

## Getting Started

1. **Environment Setup**:
   ```bash
   python scripts/bootstrap_env.py
   conda activate chrono_membench_cpu  # or chrono_membench_gpu
   pip install -e .
   ```

2. **Run Tests**:
   ```bash
   pytest tests/smoke/  # Basic functionality
   pytest tests/unit/   # Component tests
   pytest tests/        # Full test suite
   ```

3. **Import Components**:
   ```python
   from algoverse.chrono.chrono_sae import models, analysis
   from algoverse.chrono.membench_x import benchmarks
   from algoverse.chrono.training import orchestrator
   ```

## Dependencies

- **Core**: PyTorch 2.5+, Transformers 4.46+, Datasets 2.15+
- **Development**: pytest, black, isort, pre-commit
- **Platform**: CUDA 12.1+ (GPU), MPS (macOS), CPU fallback
- **Optional**: wandb

---

*This architecture is designed to be modular, extensible, and maintainable while supporting the complex requirements of memory analysis in large language models.*
