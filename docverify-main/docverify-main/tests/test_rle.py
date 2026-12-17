"""RLE encode/decode round-trip."""

from __future__ import annotations

import numpy as np

from docverify.utils.rle import mask_to_rle, rle_to_mask


def test_rle_roundtrip():
    mask = np.zeros((32, 48), dtype=np.uint8)
    mask[5:15, 10:20] = 1
    counts = mask_to_rle(mask)
    recovered = rle_to_mask(counts, mask.shape)
    assert recovered.shape == mask.shape
    assert np.array_equal(recovered, mask)


def test_rle_empty():
    mask = np.zeros((8, 8), dtype=np.uint8)
    counts = mask_to_rle(mask)
    recovered = rle_to_mask(counts, mask.shape)
    assert recovered.sum() == 0
