"""Copy and compare planner state without perturbing its random streams."""
import hashlib
from collections import deque

import numpy as np
import torch


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu(item) for item in value)
    return value


def digest(value):
    """Historical array/state digest, retained for behavior comparison."""
    result = hashlib.sha256()

    def visit(item):
        if torch.is_tensor(item):
            item = item.detach().cpu().contiguous().numpy()
        if isinstance(item, np.ndarray) and item.dtype.hasobject:
            visit(item.tolist())
        elif isinstance(item, np.ndarray):
            result.update(b"array" + str(item.dtype).encode() + str(item.shape).encode())
            result.update(item.tobytes())
        elif isinstance(item, dict):
            result.update(b"dict")
            for key in sorted(item, key=str):
                if str(key) not in ("render_time", "wall_clock", "wall_clock_per_env", "guidance_seconds"):
                    visit(str(key))
                    visit(item[key])
        elif isinstance(item, (list, tuple, deque)):
            result.update(b"seq" + str(len(item)).encode())
            for child in item:
                visit(child)
        else:
            result.update((type(item).__name__ + ":" + repr(item)).encode())

    visit(value)
    return result.hexdigest()
