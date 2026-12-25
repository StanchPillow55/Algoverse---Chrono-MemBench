"""How stable SAE features are between training checkpoints.

A snapshot is a [tokens, features] matrix: the SAE's activations on one fixed
set of probe tokens. Because the probe never changes, column i of two snapshots
is the same feature seen at two points in training.
"""

from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

ALIVE_THRESHOLD = 1e-6


def alive_features(snapshot: torch.Tensor) -> torch.Tensor:
    """Boolean mask of features that fire on at least one probe token."""
    return (snapshot > ALIVE_THRESHOLD).any(dim=0)


def temporal_purity(
    snapshots: Sequence[torch.Tensor], window: int = 3, threshold: float = 0.8
) -> Dict[str, float]:
    """Compare the newest snapshot with up to `window - 1` earlier ones.

    `temporal_purity` is the mean cosine similarity of each feature's activation
    pattern, over features alive in either snapshot. `stable_fraction` is the
    share of those features whose similarity reaches `threshold`. Both are 0
    until there are two snapshots.
    """
    if len(snapshots) < 2:
        return {"temporal_purity": 0.0, "stable_fraction": 0.0}
    current = snapshots[-1]
    purities, stable = [], []
    for previous in snapshots[-window:-1] if window > 1 else snapshots[-2:-1]:
        alive = alive_features(current) | alive_features(previous)
        if not alive.any():
            continue
        similarity = F.cosine_similarity(current[:, alive], previous[:, alive], dim=0)
        purities.append(similarity.mean().item())
        stable.append((similarity >= threshold).float().mean().item())
    if not purities:
        return {"temporal_purity": 0.0, "stable_fraction": 0.0}
    return {
        "temporal_purity": sum(purities) / len(purities),
        "stable_fraction": sum(stable) / len(stable),
    }


def feature_births(previous: torch.Tensor, current: torch.Tensor) -> List[int]:
    """Indices of features that fire now but were silent in the previous snapshot."""
    return torch.nonzero(alive_features(current) & ~alive_features(previous)).flatten().tolist()
