"""Run-length encoding helpers for compact mask storage."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def mask_to_rle(mask: np.ndarray) -> List[int]:
    """COCO-style RLE counts for a binary mask (Fortran order flatten)."""
    flat = np.asfortranarray(mask.astype(np.uint8)).ravel(order="F")
    if flat.size == 0:
        return []
    # prepend opposite value so runs always start cleanly
    diffs = np.diff(flat, prepend=flat[0] ^ 1)
    change_idx = np.where(diffs != 0)[0]
    counts: List[int] = []
    # if first pixel is 1, leading zero-run of length 0
    if flat[0] == 1:
        counts.append(0)
    run_lengths = np.diff(np.append(change_idx, flat.size))
    counts.extend(int(x) for x in run_lengths)
    return counts


def rle_to_mask(counts: List[int], shape: Tuple[int, int]) -> np.ndarray:
    """Decode COCO-style RLE counts to a binary (H, W) mask."""
    h, w = shape
    total = h * w
    flat = np.zeros(total, dtype=np.uint8)
    pos = 0
    val = 0
    for c in counts:
        if c > 0:
            flat[pos : pos + c] = val
            pos += c
        val = 1 - val
    return flat.reshape((h, w), order="F")
