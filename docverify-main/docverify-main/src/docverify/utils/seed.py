"""Deterministic seeding across the full stack."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np


def seed_everything(seed: int = 42, deterministic_cudnn: bool = True) -> int:
    """Seed Python, NumPy, and (if available) PyTorch for reproducibility.

    Sets PYTHONHASHSEED so hash randomization does not break determinism
    across process restarts. When ``deterministic_cudnn`` is True, forces
    cuDNN into deterministic mode (may reduce throughput).

    Returns the seed that was applied.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_cudnn:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # Avoid hard-fail + CuBLAS spam on Windows; still seed fully.
            # Set CUBLAS_WORKSPACE_CONFIG for stricter matmul determinism if desired.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            try:
                torch.use_deterministic_algorithms(False)
            except (TypeError, AttributeError):
                pass
    except ImportError:
        pass

    return seed


def worker_init_fn(worker_id: int, base_seed: Optional[int] = None) -> None:
    """DataLoader worker init — keeps multi-worker loading deterministic."""
    if base_seed is None:
        base_seed = int(os.environ.get("PYTHONHASHSEED", "42"))
    worker_seed = (base_seed + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    try:
        import torch

        torch.manual_seed(worker_seed)
    except ImportError:
        pass
