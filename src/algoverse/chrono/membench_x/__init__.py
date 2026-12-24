"""
MemBench-X: memory benchmarks, evaluators and training metric hooks.

`metrics` is imported on demand because it needs tensorboard.
"""

__version__ = "0.1.0"
__author__ = "Chrono-MemBench Team"

from . import benchmarks, evaluators

__all__ = ["benchmarks", "evaluators", "metrics"]
