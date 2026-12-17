"""
Random seeds shared by all training scripts.

Two seeds are kept apart on purpose:

* ``split_seed`` fixes which participants land in train / val / test (and which scans a ``max_scans``
  subset keeps).  Keep it constant across runs that are to be compared, so every run sees the same
  validation and test scans and the test set stays sealed.
* ``seed`` fixes the randomness of one training run (weight initialisation, data order, dropout, the
  forest's bootstrap).  Vary it to measure how much a result depends on chance.

``split_seed`` falls back to ``seed`` when it is not set, so a config written before the two were
separated gives the same split as before.
"""

from __future__ import annotations

import random

import numpy as np

DEFAULT_SEED = 42


def get_seed(cfg: dict) -> int:
    """Seed for one training run (initialisation, data order, dropout)."""
    return int(cfg.get("seed", DEFAULT_SEED))


def get_split_seed(cfg: dict) -> int:
    """Seed for the participant-level train/val/test split; defaults to ``seed``."""
    split = cfg.get("split_seed")
    return get_seed(cfg) if split is None else int(split)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch, including CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # the random forest does not need torch
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
