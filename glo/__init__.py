"""Generalized locally optimum (GLO) rolling bearing fault detection.

Code accompanying "Model-Based Rolling Bearing Fault Detection at Low SNRs" (IEEE TSP).
"""
import importlib

__all__ = [
    "benchmarks",
    "decimation",
    "detector",
    "envelope",
    "evaluation",
    "filters",
    "multiharmonic",
    "noise_models",
    "pulse_train",
    "simulation",
]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
