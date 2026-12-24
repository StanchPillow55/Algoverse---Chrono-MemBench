"""Route-SAE: the sparse autoencoder trained next to a language model."""

from typing import Tuple

import torch
import torch.nn as nn


class RouteSAE(nn.Module):
    """ReLU sparse autoencoder over hidden states.

    Dropout acts on the latent features, and its rate is changed during training
    by TemporalDropoutScheduler. The decoder is linear: hidden states are not
    limited to [0, 1], so a squashing output could not reconstruct them.
    """

    def __init__(self, input_dim: int, latent_dim: int, dropout_rate: float = 0.0):
        super().__init__()
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.decoder = nn.Linear(latent_dim, input_dim)

    def set_dropout_rate(self, rate: float) -> None:
        self.dropout.p = rate

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encoder(x))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (reconstruction, latent features)."""
        z = self.dropout(self.encode(x))
        return self.decoder(z), z
