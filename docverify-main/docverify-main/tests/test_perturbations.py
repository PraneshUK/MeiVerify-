"""Perturbation ops: shape/dtype preserved, deterministic under fixed seed."""

from __future__ import annotations

import numpy as np
import pytest

from docverify.eval.perturbations import (
    PERTURBATION_OPS,
    apply_perturbation,
    severity_label,
)


@pytest.fixture
def rgb_image() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(128, 96, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", list(PERTURBATION_OPS.keys()))
def test_preserves_shape_dtype(rgb_image: np.ndarray, name: str):
    params = {
        "jpeg_recompress": {"quality": 60},
        "downscale_upscale": {"scale": 0.5},
        "gaussian_blur": {"sigma": 1.0},
        "motion_blur": {"kernel": 5},
        "brightness_contrast": {"brightness": 0.1, "contrast": -0.1},
        "noise": {"gaussian_std": 5, "poisson_scale": 0.01},
        "screenshot": {"dpi": 96},
        "print_scan": {"rotation_deg": 1.0, "paper_texture": 0.05, "moire": 0.02, "resample": 0.9},
        "realistic_upload": {"downscale": 0.7, "jpeg_quality": 60, "blur_sigma": 0.8},
    }[name]
    out = apply_perturbation(rgb_image, name, params, seed=42)
    assert out.shape == rgb_image.shape
    assert out.dtype == np.uint8


def test_noise_deterministic_under_seed(rgb_image: np.ndarray):
    a = apply_perturbation(rgb_image, "noise", {"gaussian_std": 10}, seed=123)
    b = apply_perturbation(rgb_image, "noise", {"gaussian_std": 10}, seed=123)
    c = apply_perturbation(rgb_image, "noise", {"gaussian_std": 10}, seed=999)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_print_scan_deterministic(rgb_image: np.ndarray):
    params = {"rotation_deg": 2.0, "paper_texture": 0.08, "moire": 0.04, "resample": 0.85}
    a = apply_perturbation(rgb_image, "print_scan", params, seed=7)
    b = apply_perturbation(rgb_image, "print_scan", params, seed=7)
    assert np.array_equal(a, b)


def test_severity_label():
    assert "quality=60" in severity_label("jpeg_recompress", {"quality": 60})


def test_unknown_raises(rgb_image: np.ndarray):
    with pytest.raises(KeyError):
        apply_perturbation(rgb_image, "not_a_real_op", {})
