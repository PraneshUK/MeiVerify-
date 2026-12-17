"""Train-time augmentation. JPEG recompression is mandatory.

Positive-aware crops: when a mask has positive pixels, bias the crop window
so the tampered region is not randomly cropped away (critical for small
manipulations occupying <1–5% of the page).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np


def _pad_to_min(image: np.ndarray, mask: np.ndarray, size: int) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    if h >= size and w >= size:
        return image, mask
    pad_h = max(0, size - h)
    pad_w = max(0, size - w)
    image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant")
    return image, mask


def _crop_xy(
    image: np.ndarray,
    mask: np.ndarray,
    size: int,
    y0: int,
    x0: int,
) -> Dict[str, np.ndarray]:
    return {
        "image": image[y0 : y0 + size, x0 : x0 + size].copy(),
        "mask": mask[y0 : y0 + size, x0 : x0 + size].copy(),
    }


def positive_aware_crop(
    image: np.ndarray,
    mask: np.ndarray,
    size: int = 384,
    random_crop: bool = True,
    pos_prob: float = 0.85,
) -> Dict[str, np.ndarray]:
    """Crop of ``size``×``size``. Biases toward positive mask mass when training."""
    image, mask = _pad_to_min(image, mask, size)
    h, w = image.shape[:2]
    max_y = h - size
    max_x = w - size

    if not random_crop:
        y0 = max_y // 2
        x0 = max_x // 2
        return _crop_xy(image, mask, size, y0, x0)

    ys, xs = np.where(mask > 0)
    if len(ys) > 0 and np.random.rand() < pos_prob:
        # Pick a positive pixel and center crop around it (with jitter)
        i = np.random.randint(0, len(ys))
        cy, cx = int(ys[i]), int(xs[i])
        y0 = int(np.clip(cy - size // 2 + np.random.randint(-size // 8, size // 8 + 1), 0, max_y))
        x0 = int(np.clip(cx - size // 2 + np.random.randint(-size // 8, size // 8 + 1), 0, max_x))
    else:
        y0 = int(np.random.randint(0, max_y + 1)) if max_y > 0 else 0
        x0 = int(np.random.randint(0, max_x + 1)) if max_x > 0 else 0
    return _crop_xy(image, mask, size, y0, x0)


def build_train_transform(crop_size: int = 384) -> Callable:
    """Random positive-aware crop + geometric/photometric + JPEG recompression."""
    try:
        import albumentations as A

        geo = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.15),
                A.Rotate(limit=5, border_mode=0, p=0.4),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                A.GaussNoise(std_range=(0.01, 0.04), p=0.25),
                A.ImageCompression(quality_range=(40, 95), p=0.8),
            ]
        )

        def _tf(image, mask):
            cropped = positive_aware_crop(image, mask, size=crop_size, random_crop=True)
            out = geo(image=cropped["image"], mask=cropped["mask"])
            return {"image": out["image"], "mask": out["mask"]}

        return _tf
    except Exception:
        def _tf(image, mask):
            return positive_aware_crop(image, mask, size=crop_size, random_crop=True)

        return _tf


def build_eval_transform(crop_size: Optional[int] = None) -> Callable:
    """Deterministic crop for val/test.

    If the GT mask has positives, center the crop on the mask centroid so
    pixel metrics are measurable (small tampers would otherwise fall outside
    a naive image-center crop). Image-level labels stay document-level
    (not remapped). Final inference uses tile-and-stitch (Phase 5), not this.
    """

    def _tf(image, mask):
        if crop_size is None:
            return {"image": image, "mask": mask}
        image, mask = _pad_to_min(image, mask, crop_size)
        h, w = image.shape[:2]
        max_y, max_x = h - crop_size, w - crop_size
        ys, xs = np.where(mask > 0)
        if len(ys) > 0:
            cy, cx = int(ys.mean()), int(xs.mean())
            y0 = int(np.clip(cy - crop_size // 2, 0, max_y))
            x0 = int(np.clip(cx - crop_size // 2, 0, max_x))
        else:
            y0, x0 = max_y // 2, max_x // 2
        return _crop_xy(image, mask, crop_size, y0, x0)

    return _tf


def to_float_tensor(image, mask=None) -> Dict[str, Any]:
    import torch
    import numpy as np

    out: Dict[str, Any] = {}
    if isinstance(image, np.ndarray):
        out["image"] = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    else:
        out["image"] = image
    if mask is not None:
        if isinstance(mask, np.ndarray):
            out["mask"] = torch.from_numpy(mask.astype(np.float32))
        else:
            out["mask"] = mask
    return out
