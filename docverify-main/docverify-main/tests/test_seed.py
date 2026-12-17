"""Seeding utility must set PYTHONHASHSEED and be deterministic for numpy/random."""

from __future__ import annotations

import os
import random

import numpy as np

from docverify.utils.seed import seed_everything


def test_seed_sets_hashseed_and_reproduces_numpy():
    seed_everything(123)
    assert os.environ["PYTHONHASHSEED"] == "123"
    a = np.random.rand(8)
    r1 = random.random()

    seed_everything(123)
    b = np.random.rand(8)
    r2 = random.random()

    assert np.allclose(a, b)
    assert r1 == r2


def test_different_seeds_differ():
    seed_everything(1)
    a = np.random.rand(16)
    seed_everything(2)
    b = np.random.rand(16)
    assert not np.allclose(a, b)
