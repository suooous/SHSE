"""Resolve the single frozen H-JEPA implementation bundled with SHSE."""
from pathlib import Path
import sys


def activate():
    root = Path(__file__).resolve().parents[1] / "_vendor"
    # Serialized upstream objects refer to their original top-level modules.
    # Reject an already imported, different backbone rather than mix versions.
    for name in ("stable_worldmodel", "planning_eval", "hierarchical_solver"):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise RuntimeError(f"{name} was imported from another backbone; start a fresh Python process.")
    for directory in (root, root / "h_jepa"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    return root


def modules():
    activate()
    import planning_eval
    import stable_worldmodel
    return planning_eval, stable_worldmodel
