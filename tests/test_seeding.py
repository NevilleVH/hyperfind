"""``seed`` (one run's randomness) and ``split_seed`` (the train/val/test split) are separate."""

import random

import numpy as np
import pytest

from hyperfind.utils.seeding import get_seed, get_split_seed, set_seed


def test_split_seed_defaults_to_seed():
    assert get_split_seed({"seed": 7}) == 7
    assert get_split_seed({}) == get_seed({}) == 42


def test_split_seed_is_independent_of_seed():
    cfg = {"seed": 1, "split_seed": 42}
    assert get_seed(cfg) == 1
    assert get_split_seed(cfg) == 42
    assert get_split_seed({"seed": 1, "split_seed": 0}) == 0   # 0 is a real seed, not "unset"


def test_set_seed_makes_python_numpy_and_torch_reproducible():
    torch = pytest.importorskip("torch")

    def draw():
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    set_seed(3)
    a = draw()
    set_seed(3)
    b = draw()
    set_seed(4)
    c = draw()
    assert a == b
    assert a != c
