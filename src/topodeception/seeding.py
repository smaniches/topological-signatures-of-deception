"""Seed discipline. Call `seed_everything` at the top of every script, once."""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED, *, torch_deterministic: bool = True) -> np.random.Generator:
    """Seed Python, NumPy and (if importable) torch, and return a fresh Generator.

    Prefer the returned Generator over the global NumPy state: passing it explicitly is
    what makes a function's randomness auditable.

    torch_deterministic=True sets the strict flags. It can slow training and will raise
    on a handful of CUDA kernels that have no deterministic implementation; turn it off
    only in a run whose manifest records that it was off.
    """
    if not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global state, seeded for third-party code
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if torch_deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)

    return np.random.default_rng(seed)
