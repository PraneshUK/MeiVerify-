"""Shared image decoding, resizing, colormap, and base64 encoding helpers."""

from __future__ import annotations

import base64
import io
import warnings
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Guard against decompression-bomb images (e.g. tiny PNG expanding to 100M+ pixels -> OOM)
Image.MAX_IMAGE_PIXELS = 40_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)


def bytes_to_bgr(data: bytes) -> Tuple[np.ndarray, dict]:
    """Decode uploaded image bytes into BGR uint8 array + file/image metadata."""
    try:
        pil = Image.open(io.BytesIO(data))
        if pil.width * pil.height > 40_000_000:
            raise ValueError("Image resolution exceeds the 40 megapixel safety limit.")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds safe decompression limits.") from exc
    except UnidentifiedImageError as exc:
        if data[:12].find(b"ftypheic") != -1 or data[:12].find(b"ftypheix") != -1 or data[:12].find(b"ftypmif1") != -1:
            raise ValueError(
                "iPhone HEIC/HEIF photo format detected; please share as JPEG/PNG (iOS Camera > Formats > Most Compatible)."
            ) from exc
        raise
    fmt = (pil.format or "UNKNOWN").upper()
    info_keys = list(pil.info.keys())
    has_exif = bool(pil.info.get("exif")) or bool(getattr(pil, "_getexif", lambda: None)())
    pil = ImageOps.exif_transpose(pil)
    rgb = np.asarray(pil.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    meta = {
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "format": fmt,
        "byte_size": len(data),
        "has_exif": has_exif,
        "info_keys": info_keys[:12],
    }
    return bgr, meta


def bgr_to_data_url(bgr: np.ndarray, max_dim: int = 1200, fmt: str = "PNG") -> str:
    """Encode BGR numpy array to base64 data URL, capping long edge for fast web preview."""
    h, w = bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        pil.save(buf, format="JPEG", quality=88)
        mime = "image/jpeg"
    else:
        pil.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def rgb_to_data_url(rgb: np.ndarray, max_dim: int = 1200, fmt: str = "PNG") -> str:
    return bgr_to_data_url(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), max_dim=max_dim, fmt=fmt)


def gray_to_heatmap_bgr(gray_01: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Convert normalized [0, 1] 2D float array to colorized BGR heatmap."""
    norm = np.clip(gray_01, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    return cv2.applyColorMap(u8, colormap)


def overlay_heatmap_bgr(
    base_bgr: np.ndarray,
    map_01: np.ndarray,
    alpha: float = 0.48,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    heat = gray_to_heatmap_bgr(map_01, colormap=colormap)
    if heat.shape[:2] != base_bgr.shape[:2]:
        heat = cv2.resize(heat, (base_bgr.shape[1], base_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(base_bgr, 1.0 - alpha, heat, alpha, 0.0)


def make_thumbnail_data_url(bgr: np.ndarray, size: int = 160) -> str:
    return bgr_to_data_url(bgr, max_dim=size, fmt="JPEG")
