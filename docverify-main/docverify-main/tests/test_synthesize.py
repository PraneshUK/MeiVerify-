"""Synthetic generator unit tests."""

from __future__ import annotations

import random

import numpy as np

from docverify.data.synthesize import (
    MANIP_TYPES,
    apply_random_tamper,
    finalize_sample,
    jpeg_recompress,
)


def _blank_doc(h=400, w=300):
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    img[50:80, 40:200] = 30  # fake text bar
    img[100:130, 40:180] = 40
    return img


def test_jpeg_recompress_shape():
    img = _blank_doc()
    out = jpeg_recompress(img, 75)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_each_manip_type_binary_mask_and_area():
    rng = random.Random(0)
    img = _blank_doc()
    donor = _blank_doc(h=420, w=320)
    for m in MANIP_TYPES:
        result = apply_random_tamper(img, rng, donor=donor, manip_type=m)
        assert result.mask.shape == img.shape[:2]
        assert set(np.unique(result.mask)).issubset({0, 1})
        assert result.mask.any(), f"{m} produced empty mask"
        frac = float(result.mask.mean())
        assert 0.0005 <= frac <= 0.5, f"{m} area frac {frac}"


def test_finalize_matched_recompress():
    rng = random.Random(1)
    img = _blank_doc()
    out, mask, q = finalize_sample(img, np.zeros(img.shape[:2], dtype=np.uint8), rng)
    assert out.shape == img.shape
    assert 40 <= q <= 95
