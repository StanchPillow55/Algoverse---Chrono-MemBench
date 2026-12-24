# Chrono-MemBench Training

Chrono training fine-tunes a language model with LoRA and, beside it, trains a sparse autoencoder (Route-SAE) on the model's final hidden states. It then measures how stable the SAE's features are as training goes on. Set up data and models with [TRAINING_README.md](TRAINING_README.md) first.

## Commands

Run these from the repository root.

```bash
# Train with the main config
chrono-cli chrono-train --config configs/chrono_membench.yaml

# Same config, other model
chrono-cli quick-chrono llama-3-8b --output_dir outputs/llama_chrono

# Override parts of the config
chrono-cli chrono-train --config configs/chrono_membench.yaml \
    --temporal_dropout_rate 0.3 --no-feature_alignment_enabled --wandb_project my-project

# Make a new config from the main one
chrono-cli create-config my_experiment --model_type gemma-2b --sae_latent_dim 4096 --max_steps 10000

# Summarise finished runs
chrono-cli analyze-results --results_dir outputs/chrono

# Memory benchmarks on any causal language model
chrono-cli evaluate-memory outputs/some_full_model
```

## The `chrono:` section

```yaml
chrono:
  temporal_dropout:
    enabled: true
    initial_rate: 0.2
    schedule: "cosine"        # cosine, linear or constant
    min_rate: 0.05
  route_sae:
    enabled: true
    latent_dim: 2048
    sparsity_weight: 0.1
    reconstruction_weight: 1.0
  feature_alignment:
    enabled: true
    weight: 0.05
  checkpointing:
    max_checkpoints: 10
  temporal_purity:
    enabled: true
    similarity_threshold: 0.8
    window_size: 3
  monitoring:
    wandb_project: "chrono-membench"
    dashboard_enabled: true   # only takes effect with environment.logging.wandb: true
```

These keys appear in some configs but are not read yet: `route_sae.update_frequency`, `checkpointing.checkpoint_every_n_steps`, `save_features`, `save_sae_state`, `temporal_purity.compute_every_n_steps`, `monitoring.update_interval`, `monitoring.track_metrics`, and the `experiment.ablation` block. Checkpoints follow `training.save_steps`, and purity is computed at every `training.eval_steps`.

## What is computed

- **Loss**: language model loss + 0.1 x (reconstruction + sparsity) + alignment weight x alignment. The SAE learns at a tenth of the model's learning rate. Evaluation loss is the language model loss alone, so it can be compared with standard training.
- **Temporal dropout**: dropout on the SAE's latent features. Its rate follows the schedule.
- **Feature alignment**: squared distance of attention from an even spread, summed over layers.
- **Temporal purity**: at each evaluation the SAE encodes the same few validation texts. Purity is the mean cosine similarity between each feature's activations now and at up to `window_size - 1` earlier evaluations. `stable_fraction` is the share of features above `similarity_threshold`.
- **Feature births**: features that fire now but did not at the previous evaluation.

## Output

```
outputs/chrono/
├── checkpoint-500/             # adapter, sae.pt, features.pt, temporal_metrics.json
├── final_checkpoint/
├── evaluation_report.json      # purity scores, births, settings
└── chrono_training.log
```

## Steering

```python
import torch
from algoverse.chrono.chrono_sae.analysis import steer_features
from algoverse.chrono.chrono_sae.models import RouteSAE

sae = RouteSAE(model.config.hidden_size, 2048)
sae.load_state_dict(torch.load("outputs/chrono/final_checkpoint/sae.pt"))
with steer_features(model.get_decoder(), sae, {12: 5.0}):   # feature 12, strength 5
    output = model.generate(**inputs, max_new_tokens=40)
```

## Tips

- Out of memory: lower `latent_dim`, `max_length` or `batch_size`. Alignment needs full attention matrices, so `--no-feature_alignment_enabled` saves the most.
- Purity near 0 early on is normal: the SAE starts from random weights. The first evaluation has nothing to compare with.
- Reports from full-size runs have not been published, so there are no reference values yet.
