"""Inference-time image perturbations (never used in training).

All ops preserve HxWx3 uint8 RGB shape and dtype unless noted.
Deterministic under a fixed numpy RNG seed when `seed` is provided.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def jpeg_recompress(image: np.ndarray, quality: int = 75, **_: Any) -> np.ndarray:
    quality = int(np.clip(quality, 1, 100))
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return image.copy()
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def downscale_upscale(image: np.ndarray, scale: float = 0.5, **_: Any) -> np.ndarray:
    h, w = image.shape[:2]
    scale = float(np.clip(scale, 0.05, 1.0))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def gaussian_blur(image: np.ndarray, sigma: float = 1.0, **_: Any) -> np.ndarray:
    sigma = float(max(sigma, 0.01))
    k = int(max(3, 2 * int(round(3 * sigma)) + 1))
    return cv2.GaussianBlur(image, (k, k), sigmaX=sigma, sigmaY=sigma)


def motion_blur(image: np.ndarray, kernel: int = 5, angle: float = 0.0, **_: Any) -> np.ndarray:
    k = int(max(3, kernel))
    if k % 2 == 0:
        k += 1
    kern = np.zeros((k, k), dtype=np.float32)
    kern[k // 2, :] = 1.0 / k
    # rotate kernel
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(angle), 1.0)
    kern = cv2.warpAffine(kern, M, (k, k))
    kern = kern / (kern.sum() + 1e-8)
    return cv2.filter2D(image, -1, kern)


def brightness_contrast(
    image: np.ndarray,
    brightness: float = 0.0,
    contrast: float = 0.0,
    **_: Any,
) -> np.ndarray:
    """brightness/contrast as fractional shifts (±0.2 = ±20%)."""
    img = image.astype(np.float32)
    # contrast around mid-gray
    img = (img - 127.5) * (1.0 + float(contrast)) + 127.5
    img = img + 255.0 * float(brightness)
    return np.clip(img, 0, 255).astype(np.uint8)


def add_noise(
    image: np.ndarray,
    gaussian_std: float = 10.0,
    poisson_scale: float = 0.0,
    seed: Optional[int] = None,
    **_: Any,
) -> np.ndarray:
    rng = _rng(seed)
    img = image.astype(np.float32)
    if gaussian_std and gaussian_std > 0:
        img = img + rng.normal(0.0, float(gaussian_std), size=img.shape)
    if poisson_scale and poisson_scale > 0:
        # scale image, draw poisson, unscale
        lam = np.clip(img * float(poisson_scale), 0, None)
        # poisson per-channel approx
        noise = rng.poisson(lam) - lam
        img = img + noise
    return np.clip(img, 0, 255).astype(np.uint8)


def screenshot(image: np.ndarray, dpi: int = 96, base_dpi: int = 150, **_: Any) -> np.ndarray:
    """Simulate re-render at lower DPI then back to original size."""
    scale = float(dpi) / float(base_dpi)
    scale = float(np.clip(scale, 0.2, 1.5))
    return downscale_upscale(image, scale=scale)


def print_scan(
    image: np.ndarray,
    rotation_deg: float = 1.5,
    paper_texture: float = 0.05,
    moire: float = 0.03,
    resample: float = 0.9,
    seed: Optional[int] = None,
    **_: Any,
) -> np.ndarray:
    rng = _rng(seed)
    h, w = image.shape[:2]
    # slight rotation
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(rotation_deg), 1.0)
    out = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    # paper texture
    if paper_texture > 0:
        tex = rng.normal(0, 255 * float(paper_texture), size=(h, w, 1)).astype(np.float32)
        out = np.clip(out.astype(np.float32) + tex, 0, 255).astype(np.uint8)
    # mild moiré via high-frequency sine overlay
    if moire > 0:
        yy, xx = np.mgrid[0:h, 0:w]
        pattern = (
            np.sin(xx * 0.35) * np.sin(yy * 0.41) * 255 * float(moire)
        ).astype(np.float32)
        out = np.clip(out.astype(np.float32) + pattern[..., None], 0, 255).astype(np.uint8)
    # resample
    if resample and abs(float(resample) - 1.0) > 1e-3:
        out = downscale_upscale(out, scale=float(resample))
    return out


def realistic_upload(
    image: np.ndarray,
    downscale: float = 0.7,
    jpeg_quality: int = 60,
    blur_sigma: float = 0.8,
    **_: Any,
) -> np.ndarray:
    """phone photo → downscale → JPEG → mild blur."""
    out = downscale_upscale(image, scale=float(downscale))
    out = jpeg_recompress(out, quality=int(jpeg_quality))
    out = gaussian_blur(out, sigma=float(blur_sigma))
    return out


# Registry: name -> callable(image, **params) -> image
PERTURBATION_OPS: Dict[str, Callable[..., np.ndarray]] = {
    "jpeg_recompress": jpeg_recompress,
    "downscale_upscale": downscale_upscale,
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "brightness_contrast": brightness_contrast,
    "noise": add_noise,
    "screenshot": screenshot,
    "print_scan": print_scan,
    "realistic_upload": realistic_upload,
}


def apply_perturbation(
    image: np.ndarray,
    name: str,
    params: Dict[str, Any],
    seed: Optional[int] = None,
) -> np.ndarray:
    """Apply a named perturbation. Preserves shape and uint8 RGB."""
    if image.dtype != np.uint8:
        raise TypeError(f"expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB, got {image.shape}")
    if name not in PERTURBATION_OPS:
        raise KeyError(f"unknown perturbation: {name}")
    kwargs = dict(params)
    if seed is not None and "seed" not in kwargs:
        kwargs["seed"] = seed
    out = PERTURBATION_OPS[name](image, **kwargs)
    if out.shape != image.shape:
        out = cv2.resize(out, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(out.astype(np.uint8))


def severity_label(name: str, params: Dict[str, Any]) -> str:
    """Short human-readable severity key for tables/plots."""
    if not params:
        return name
    # pick the most informative param
    parts = []
    for k, v in params.items():
        if k in {"enabled", "seed"}:
            continue
        if isinstance(v, float):
            parts.append(f"{k}={v:g}")
        else:
            parts.append(f"{k}={v}")
    return f"{name}[{','.join(parts)}]" if parts else name
