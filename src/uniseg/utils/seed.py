"""Reproducibility helpers: one call seeds every random number generator the project uses."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python's ``random``, NumPy and PyTorch (CPU, CUDA and MPS).

    Args:
        seed: The seed value.
        deterministic: Also ask cuDNN and PyTorch for deterministic kernels. This makes
            GPU runs repeatable at some cost in speed. CPU runs are repeatable either way.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS devices
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """``DataLoader`` ``worker_init_fn`` that gives each worker its own reproducible seed.

    PyTorch seeds ``torch`` in each worker from the loader's generator; this extends the
    same per-worker seed to ``random`` and NumPy, which the dataset uses for box jitter.
    """
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
