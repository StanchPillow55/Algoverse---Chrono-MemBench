"""Schedules used during training."""

import math


class TemporalDropoutScheduler:
    """Temporal dropout rate over training: `linear` or `cosine` decay, or `constant`.

    Decay runs from `initial_rate` down to `min_rate`.
    """

    SCHEDULES = ("linear", "cosine", "constant")

    def __init__(self, initial_rate: float, total_steps: int, schedule: str = "linear", min_rate: float = 0.0):
        if schedule not in self.SCHEDULES:
            raise ValueError(f"schedule must be one of {self.SCHEDULES}, got {schedule!r}")
        self.initial_rate = initial_rate
        self.min_rate = min(min_rate, initial_rate)
        self.total_steps = max(total_steps, 1)
        self.schedule = schedule

    def get_dropout_rate(self, step: int) -> float:
        if self.schedule == "constant":
            return self.initial_rate
        progress = min(max(step / self.total_steps, 0.0), 1.0)
        remaining = 1 - progress if self.schedule == "linear" else 0.5 * (1 + math.cos(math.pi * progress))
        return self.min_rate + (self.initial_rate - self.min_rate) * remaining
