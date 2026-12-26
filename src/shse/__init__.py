"""SHSE: short intermediate planning with long-horizon guidance.

Importing this package performs no downloads, model loading, or evaluation.
"""
__version__ = "1.0.0"


def __getattr__(name):
    if name == "SHSEPlanner":
        from .planner import SHSEPlanner
        return SHSEPlanner
    raise AttributeError(name)
