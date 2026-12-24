"""Steer a model by pushing its hidden states along SAE feature directions."""

from contextlib import contextmanager
from typing import Dict

import torch
import torch.nn as nn


@contextmanager
def steer_features(module: nn.Module, sae: nn.Module, strengths: Dict[int, float]):
    """Add `strength * decoder direction` to `module`'s output while active.

    `module` must produce the hidden states the SAE was trained on. RouteSAE is
    trained on the final hidden states, so pass the decoder stack:

        with steer_features(model.get_decoder(), sae, {12: 5.0}):
            model.generate(...)

    Directions are scaled to unit length, so strengths are comparable.
    """
    directions = sae.decoder.weight.detach().T  # [features, hidden]
    delta = sum(
        strength * nn.functional.normalize(directions[index], dim=0)
        for index, strength in strengths.items()
    )

    def hook(_module, _args, output):
        if not strengths:
            return output
        if isinstance(output, torch.Tensor):
            return output + delta.to(output)
        if isinstance(output, tuple):
            return (output[0] + delta.to(output[0]), *output[1:])
        output.last_hidden_state = output.last_hidden_state + delta.to(output.last_hidden_state)
        return output

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
