# Dataset Sizes and WandB Requirements Analysis

## Dataset Overview

### Dataset Sizes
| Dataset | File Size | Sample Count | Description |
|---------|-----------|--------------|-------------|
| **FineWeb-Edu** | 254 MB | 50,000 | High-quality educational web content |
| **Orca Math** | 24 MB | 25,000 | Mathematical reasoning problems |
| **WikiText-103** | 5.9 MB | 20,000 | Wikipedia articles for language modeling |
| **BookCorpus** | 1.0 MB | 15,000 | Book text for language modeling |
| **TOTAL** | **285 MB** | **110,000 samples** | Mixed educational datasets |

### Dataset Distribution (Mixing Ratios)
- **FineWeb-Edu**: 40%
- **WikiText-103**: 30%
- **Orca Math**: 20%
- **BookCorpus**: 10%

The ratios decide how many texts are drawn from each source. By default the mixed set is as large as the smallest dataset available, so 15,000 texts when all four are present.

Counts are the limits in `scripts/download_datasets.py`. File sizes were recorded in July 2025 and may differ if the sources change.

## With `configs/chrono_membench.yaml`

- 5,000 optimizer steps of 8 texts (batch size 1, 8 accumulation steps), at most 512 tokens each
- Evaluation every 250 steps (20 times) on up to 2,000 texts
- A checkpoint every 500 steps; the last 10 are kept

## What gets logged

To TensorBoard by default, and to WandB when it is turned on:

| When | Metrics |
|---|---|
| Every 50 steps | total loss, language model loss, learning rate, gradient norm, SAE reconstruction and sparsity loss, alignment loss, temporal dropout rate |
| Every evaluation | validation loss, perplexity, temporal purity, stable fraction, feature births |

Only numbers are sent to WandB. Adapters, SAE weights and feature snapshots stay in the output folder. Check [WandB's pricing page](https://wandb.ai/site/pricing) for current plan limits.
