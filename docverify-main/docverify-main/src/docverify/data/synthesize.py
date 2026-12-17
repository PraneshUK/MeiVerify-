"""Synthetic tamper generator with compression-history matching (§5.6, §6)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from docverify.utils.logging import get_logger

logger = get_logger(__name__)

MANIP_TYPES = ("copy_move", "splice", "text_replace", "erasure")


@dataclass
class TamperResult:
    image: np.ndarray  # RGB uint8
    mask: np.ndarray  # binary uint8 {0,1}, same H,W
    manip_type: str
    region_area_frac: float
    meta: Dict[str, Any]


def _try_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def jpeg_recompress(image_rgb: np.ndarray, quality: int) -> np.ndarray:
    """Whole-image JPEG recompression (shared final compression history)."""
    quality = int(np.clip(quality, 20, 100))
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return image_rgb
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def estimate_jpeg_quality_proxy(image_rgb: np.ndarray) -> Dict[str, float]:
    """Cheap compression-metadata proxies (no true QT tables from pixels).

    Used by the shortcut probe — features that a leaky generator might expose.
    """
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    sizes = {}
    for q in (30, 50, 70, 90):
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        sizes[q] = float(len(buf)) if ok else 0.0
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # High-frequency energy via Laplacian
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    h, w = gray.shape
    return {
        "file_size_q70": sizes.get(70, 0.0),
        "size_ratio_30_90": sizes[30] / max(sizes[90], 1.0),
        "size_ratio_50_90": sizes[50] / max(sizes[90], 1.0),
        "lap_var": float(lap.var()),
        "mean_luma": float(gray.mean()),
        "std_luma": float(gray.std()),
        "pixels": float(h * w),
        "aspect": float(w) / max(h, 1),
    }


def _feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Soft alpha from binary mask."""
    if radius <= 0:
        return mask.astype(np.float32)
    k = 2 * radius + 1
    soft = cv2.GaussianBlur(mask.astype(np.float32), (k, k), radius * 0.6)
    return np.clip(soft, 0.0, 1.0)


def _match_local_stats(
    src: np.ndarray,
    dst_patch: np.ndarray,
) -> np.ndarray:
    """Match source region mean/std to destination local stats per channel."""
    out = src.astype(np.float32)
    for c in range(3):
        s = out[:, :, c]
        d = dst_patch[:, :, c].astype(np.float32)
        s_std = s.std() + 1e-6
        d_std = d.std() + 1e-6
        out[:, :, c] = (s - s.mean()) / s_std * d_std + d.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def _blend(base: np.ndarray, patch: np.ndarray, alpha: np.ndarray, y1: int, x1: int) -> np.ndarray:
    h, w = alpha.shape
    y2, x2 = y1 + h, x1 + w
    region = base[y1:y2, x1:x2].astype(np.float32)
    a = alpha[..., None]
    blended = region * (1.0 - a) + patch.astype(np.float32) * a
    out = base.copy()
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _random_region_box(
    h: int,
    w: int,
    rng: random.Random,
    area_frac_range: Tuple[float, float] = (0.001, 0.15),
    boxes: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[int, int, int, int]:
    """Return x1,y1,x2,y2. Prefer OCR boxes when available."""
    if boxes:
        b = rng.choice(list(boxes))
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        # Expand slightly
        pad = rng.randint(2, 12)
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)
        if (x2 - x1) >= 8 and (y2 - y1) >= 8:
            return x1, y1, x2, y2

    area = h * w
    frac = rng.uniform(*area_frac_range)
    target = max(64, int(area * frac))
    # Random aspect
    aspect = rng.uniform(0.3, 3.0)
    rh = int(np.sqrt(target / aspect))
    rw = int(rh * aspect)
    rh = int(np.clip(rh, 12, h // 2))
    rw = int(np.clip(rw, 12, w // 2))
    x1 = rng.randint(0, max(0, w - rw))
    y1 = rng.randint(0, max(0, h - rh))
    return x1, y1, x1 + rw, y1 + rh


def _add_local_noise(patch: np.ndarray, rng: random.Random, strength: float = 3.0) -> np.ndarray:
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.standard_normal(patch.shape) * strength
    return np.clip(patch.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _connected_component_box(image: np.ndarray, rng: random.Random) -> Optional[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Ink is dark on light paper
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    candidates = []
    h, w = gray.shape
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < 80 or area > 0.15 * h * w:
            continue
        if ww < 10 or hh < 8:
            continue
        candidates.append((x, y, x + ww, y + hh))
    if not candidates:
        return None
    return rng.choice(candidates)


def _irregular_alpha(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Non-rectangular soft alpha so splices are not hard boxes."""
    mask = np.zeros((h, w), dtype=np.uint8)
    # Ellipse / blob covering most of the region
    cx, cy = w // 2, h // 2
    ax = int(w * rng.uniform(0.35, 0.48))
    ay = int(h * rng.uniform(0.35, 0.48))
    cv2.ellipse(mask, (cx, cy), (max(ax, 4), max(ay, 4)), rng.uniform(0, 40), 0, 360, 255, -1)
    # Optional jagged edge via noise threshold
    if rng.random() < 0.5:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).random((h, w))
        mask = np.where((mask > 0) & (noise > 0.15), 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    radius = rng.randint(3, 9)
    return _feather_mask((mask > 0).astype(np.uint8), radius=radius)


def _seamless_or_blend(
    base: np.ndarray,
    patch: np.ndarray,
    alpha: np.ndarray,
    dy: int,
    dx: int,
    rng: random.Random,
) -> np.ndarray:
    """Prefer Poisson seamlessClone when mask is solid enough; else alpha blend."""
    ph, pw = alpha.shape
    if ph < 8 or pw < 8:
        return _blend(base, patch, alpha, dy, dx)
    binary = (alpha > 0.4).astype(np.uint8) * 255
    if binary.mean() < 5:
        return _blend(base, patch, alpha, dy, dx)
    try:
        center = (dx + pw // 2, dy + ph // 2)
        # seamlessClone needs full-size patch canvas
        canvas = base.copy()
        # Place patch into a same-size image at destination for clone source
        src_full = base.copy()
        src_full[dy : dy + ph, dx : dx + pw] = patch
        mask_full = np.zeros(base.shape[:2], dtype=np.uint8)
        mask_full[dy : dy + ph, dx : dx + pw] = binary
        flag = cv2.NORMAL_CLONE if rng.random() < 0.5 else cv2.MIXED_CLONE
        cloned = cv2.seamlessClone(
            cv2.cvtColor(src_full, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(base, cv2.COLOR_RGB2BGR),
            mask_full,
            center,
            flag,
        )
        return cv2.cvtColor(cloned, cv2.COLOR_BGR2RGB)
    except Exception:  # noqa: BLE001
        return _blend(base, patch, alpha, dy, dx)


def manip_copy_move(
    image: np.ndarray,
    rng: random.Random,
    boxes: Optional[Sequence[Dict[str, Any]]] = None,
) -> TamperResult:
    h, w = image.shape[:2]
    region = _connected_component_box(image, rng)
    if region is None:
        x1, y1, x2, y2 = _random_region_box(h, w, rng, boxes=boxes)
    else:
        x1, y1, x2, y2 = region
    # Expand slightly so we capture ink context
    pad = rng.randint(2, 10)
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    patch = image[y1:y2, x1:x2].copy()
    ph, pw = patch.shape[:2]
    # Destination away from source
    dx, dy = 0, 0
    for _ in range(30):
        dx = rng.randint(0, max(0, w - pw))
        dy = rng.randint(0, max(0, h - ph))
        if abs(dx - x1) + abs(dy - y1) > max(ph, pw) + 20:
            break
    # Mild affine
    angle = rng.uniform(-4, 4)
    scale = rng.uniform(0.96, 1.04)
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, scale)
    warped = cv2.warpAffine(patch, M, (pw, ph), borderMode=cv2.BORDER_REFLECT)
    dst_patch = image[dy : dy + ph, dx : dx + pw]
    if dst_patch.shape[:2] != (ph, pw):
        ph2, pw2 = dst_patch.shape[:2]
        warped = warped[:ph2, :pw2]
        ph, pw = ph2, pw2
        dst_patch = image[dy : dy + ph, dx : dx + pw]
    matched = _match_local_stats(warped, dst_patch)
    matched = _add_local_noise(matched, rng, strength=rng.uniform(1.0, 3.5))
    alpha = _irregular_alpha(ph, pw, rng)
    out = _seamless_or_blend(image, matched, alpha, dy, dx, rng)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[dy : dy + ph, dx : dx + pw] = (alpha > 0.25).astype(np.uint8)
    frac = float(mask.mean())
    return TamperResult(out, mask, "copy_move", frac, {"src": [x1, y1, x2, y2], "dst": [dx, dy, dx + pw, dy + ph]})


def manip_splice(
    image: np.ndarray,
    donor: np.ndarray,
    rng: random.Random,
    boxes: Optional[Sequence[Dict[str, Any]]] = None,
) -> TamperResult:
    h, w = image.shape[:2]
    dh, dw = donor.shape[:2]
    # Prefer ink-containing region from donor (not blank paper)
    region = _connected_component_box(donor, rng)
    if region is not None:
        x1, y1, x2, y2 = region
        pad = rng.randint(4, 16)
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(dw, x2 + pad), min(dh, y2 + pad)
    else:
        x1, y1, x2, y2 = _random_region_box(dh, dw, rng, area_frac_range=(0.005, 0.10), boxes=boxes)
    patch = donor[y1:y2, x1:x2].copy()
    # Reject near-blank patches
    if patch.std() < 8:
        # Fall back to a denser crop from donor center band
        cy = dh // 3
        patch = donor[cy : cy + max(40, dh // 8), dw // 6 : 5 * dw // 6].copy()
    scale = rng.uniform(0.8, 1.25)
    patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    ph, pw = patch.shape[:2]
    if ph >= h - 4 or pw >= w - 4:
        scale2 = min((h - 4) / max(ph, 1), (w - 4) / max(pw, 1)) * 0.85
        patch = cv2.resize(patch, None, fx=scale2, fy=scale2, interpolation=cv2.INTER_LINEAR)
        ph, pw = patch.shape[:2]
    dx = rng.randint(0, max(0, w - pw))
    dy = rng.randint(0, max(0, h - ph))
    dst_patch = image[dy : dy + ph, dx : dx + pw]
    matched = _match_local_stats(patch, dst_patch)
    matched = _add_local_noise(matched, rng, strength=rng.uniform(1.0, 4.0))
    alpha = _irregular_alpha(ph, pw, rng)
    out = _seamless_or_blend(image, matched, alpha, dy, dx, rng)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[dy : dy + ph, dx : dx + pw] = (alpha > 0.25).astype(np.uint8)
    return TamperResult(out, mask, "splice", float(mask.mean()), {"dst": [dx, dy, dx + pw, dy + ph]})


def manip_text_replace(
    image: np.ndarray,
    rng: random.Random,
    boxes: Optional[Sequence[Dict[str, Any]]] = None,
) -> TamperResult:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = _random_region_box(h, w, rng, area_frac_range=(0.002, 0.08), boxes=boxes)
    # Prefer field value boxes
    if boxes:
        val_boxes = [b for b in boxes if b.get("kind") == "field_value"]
        if val_boxes:
            b = rng.choice(val_boxes)
            x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
            pad = rng.randint(1, 6)
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

    out = image.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    # Inpaint region
    region_mask = np.zeros((h, w), dtype=np.uint8)
    region_mask[y1:y2, x1:x2] = 255
    # Soften mask edges for inpaint
    region_mask = cv2.dilate(region_mask, np.ones((3, 3), np.uint8), iterations=1)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, region_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    out = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)

    # Render replacement text
    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    font_size = max(12, int((y2 - y1) * 0.7))
    font = _try_font(font_size)
    replacements = ["XXXX", "REDACTED", "99999", "N/A", "MODIFIED", "00.00", "Jane Doe", "01/01/2099"]
    text = rng.choice(replacements)
    # Sample local ink color from nearby pixels outside region
    sample_y = min(h - 1, y2 + 2)
    sample = image[max(0, y1 - 5) : y1, x1:x2] if y1 > 5 else image[y2 : min(h, y2 + 5), x1:x2]
    if sample.size == 0:
        ink = (20, 20, 20)
    else:
        ink = tuple(int(c) for c in sample.reshape(-1, 3).mean(axis=0))
    draw.text((x1 + 2, y1 + 1), text, fill=ink, font=font)
    out = np.array(pil)
    out = _add_local_noise(out, rng, strength=rng.uniform(0.5, 2.5))
    mask[y1:y2, x1:x2] = 1
    # Feather mask slightly for area reporting
    soft = _feather_mask(mask, radius=2)
    mask = (soft > 0.25).astype(np.uint8)
    return TamperResult(out, mask, "text_replace", float(mask.mean()), {"box": [x1, y1, x2, y2], "text": text})


def manip_erasure(
    image: np.ndarray,
    rng: random.Random,
    boxes: Optional[Sequence[Dict[str, Any]]] = None,
) -> TamperResult:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = _random_region_box(h, w, rng, area_frac_range=(0.002, 0.10), boxes=boxes)
    if boxes:
        b = rng.choice(list(boxes))
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        pad = rng.randint(2, 10)
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

    region_mask = np.zeros((h, w), dtype=np.uint8)
    region_mask[y1:y2, x1:x2] = 255
    region_mask = cv2.GaussianBlur(region_mask, (5, 5), 0)
    _, region_mask = cv2.threshold(region_mask, 20, 255, cv2.THRESH_BINARY)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    method = cv2.INPAINT_TELEA if rng.random() < 0.5 else cv2.INPAINT_NS
    inpainted = cv2.inpaint(bgr, region_mask, inpaintRadius=rng.randint(3, 6), flags=method)
    out = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    out = _add_local_noise(out, rng, strength=rng.uniform(0.5, 2.0))
    mask = (region_mask > 0).astype(np.uint8)
    return TamperResult(out, mask, "erasure", float(mask.mean()), {"box": [x1, y1, x2, y2]})


def apply_random_tamper(
    image: np.ndarray,
    rng: random.Random,
    donor: Optional[np.ndarray] = None,
    boxes: Optional[Sequence[Dict[str, Any]]] = None,
    manip_type: Optional[str] = None,
) -> TamperResult:
    manip_type = manip_type or rng.choice(MANIP_TYPES)
    if manip_type == "copy_move":
        result = manip_copy_move(image, rng, boxes=boxes)
    elif manip_type == "splice":
        if donor is None:
            donor = image
        result = manip_splice(image, donor, rng, boxes=boxes)
    elif manip_type == "text_replace":
        result = manip_text_replace(image, rng, boxes=boxes)
    elif manip_type == "erasure":
        result = manip_erasure(image, rng, boxes=boxes)
    else:
        raise ValueError(f"Unknown manip_type: {manip_type}")
    return result


def finalize_sample(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    rng: random.Random,
    quality_range: Tuple[int, int] = (40, 95),
    n_recompress: int = 1,
) -> Tuple[np.ndarray, Optional[np.ndarray], int]:
    """Apply whole-image recompression; authentic and tampered share this step."""
    q = rng.randint(*quality_range)
    out = image
    for _ in range(n_recompress):
        out = jpeg_recompress(out, q)
    if mask is not None:
        # Mask is geometric — keep binary after any size-preserving ops
        mask = (mask > 0).astype(np.uint8)
    return out, mask, q


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays nested in meta to pure Python types."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def generate_dataset(
    authentic_records: List[Dict[str, Any]],
    out_root: Path,
    n_per_split: Dict[str, int],
    seed: int = 42,
    tamper_fraction: float = 0.5,
    quality_range: Tuple[int, int] = (40, 95),
    text_replace_min_frac: float = 0.25,
) -> Dict[str, Any]:
    """Build train/val/test with document-level splits and matched recompression.

    Returns manifest summary dict.
    """
    rng = random.Random(seed)
    if not authentic_records:
        raise ValueError("No authentic records provided")

    # Split by source document id
    doc_ids = [r["doc_id"] for r in authentic_records]
    rng.shuffle(doc_ids)
    n = len(doc_ids)
    n_test = max(1, int(0.15 * n))
    n_val = max(1, int(0.15 * n))
    test_ids = set(doc_ids[:n_test])
    val_ids = set(doc_ids[n_test : n_test + n_val])
    train_ids = set(doc_ids[n_test + n_val :])
    if not train_ids:  # tiny corpus
        train_ids = set(doc_ids)
        val_ids = set(doc_ids[: max(1, n // 5)])
        test_ids = set(doc_ids[max(1, n // 5) : max(2, n // 3)])

    id_to_rec = {r["doc_id"]: r for r in authentic_records}
    split_docs = {"train": train_ids, "val": val_ids, "test": test_ids}

    # Enforce zero overlap
    assert train_ids.isdisjoint(val_ids) or n < 5
    assert train_ids.isdisjoint(test_ids) or n < 5
    assert val_ids.isdisjoint(test_ids) or n < 5

    summary: Dict[str, Any] = {"seed": seed, "splits": {}, "quality_range": list(quality_range)}
    area_stats: List[float] = []

    for split, target_n in n_per_split.items():
        docs = [id_to_rec[d] for d in split_docs[split] if d in id_to_rec]
        if not docs:
            docs = authentic_records
        split_dir = out_root / "processed" / split
        img_dir = split_dir / "images"
        mask_dir = split_dir / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        records_out: List[Dict[str, Any]] = []
        # Target type balance: ≥25% text_replace among tampered
        n_tampered = int(target_n * tamper_fraction)
        n_auth = target_n - n_tampered
        type_plan: List[Optional[str]] = [None] * n_auth
        n_text = max(1, int(n_tampered * text_replace_min_frac))
        other = n_tampered - n_text
        types: List[str] = ["text_replace"] * n_text
        others = ["copy_move", "splice", "erasure"]
        for i in range(other):
            types.append(others[i % len(others)])
        rng.shuffle(types)
        type_plan.extend(types)
        rng.shuffle(type_plan)

        for i in range(target_n):
            rec = docs[i % len(docs)]
            image = load_rgb(Path(rec["image_path"]))
            boxes = rec.get("boxes") or []
            manip = type_plan[i]
            sample_id = f"{split}_{i:06d}"
            meta: Dict[str, Any] = {
                "sample_id": sample_id,
                "source_doc_id": rec["doc_id"],
                "split": split,
                "label": 0 if manip is None else 1,
                "manip_type": manip or "authentic",
            }

            if manip is None:
                # Authentic: same recompression distribution
                n_rep = rng.choice([1, 1, 2])  # match multi-compress chance
                out_img, _, q = finalize_sample(image, None, rng, quality_range, n_recompress=n_rep)
                mask = np.zeros(out_img.shape[:2], dtype=np.uint8)
                meta["jpeg_quality"] = q
                meta["n_recompress"] = n_rep
            else:
                donor_rec = rng.choice(docs)
                donor = load_rgb(Path(donor_rec["image_path"]))
                result = apply_random_tamper(image, rng, donor=donor, boxes=boxes, manip_type=manip)
                n_rep = rng.choice([1, 1, 2])
                out_img, mask, q = finalize_sample(
                    result.image, result.mask, rng, quality_range, n_recompress=n_rep
                )
                meta["jpeg_quality"] = q
                meta["n_recompress"] = n_rep
                meta["region_area_frac"] = result.region_area_frac
                meta["manip_meta"] = result.meta
                area_stats.append(result.region_area_frac)

            img_path = img_dir / f"{sample_id}.jpg"
            mask_path = mask_dir / f"{sample_id}.png"
            cv2.imwrite(
                str(img_path),
                cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), int(meta["jpeg_quality"])],
            )
            # Store mask as 0/255 PNG
            cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))
            meta["image_path"] = str(img_path.relative_to(out_root))
            meta["mask_path"] = str(mask_path.relative_to(out_root))
            meta["height"], meta["width"] = int(out_img.shape[0]), int(out_img.shape[1])
            records_out.append(meta)

            if (i + 1) % 200 == 0 or i + 1 == target_n:
                logger.info("[%s] generated %d / %d", split, i + 1, target_n)

        manifest_path = split_dir / "manifest.jsonl"
        with open(manifest_path, "w", encoding="utf-8") as f:
            for m in records_out:
                f.write(json.dumps(_jsonable(m)) + "\n")

        n_pos = sum(1 for m in records_out if m["label"] == 1)
        summary["splits"][split] = {
            "n": len(records_out),
            "n_tampered": n_pos,
            "n_authentic": len(records_out) - n_pos,
            "manifest": str(manifest_path.relative_to(out_root)),
            "source_docs": len({m["source_doc_id"] for m in records_out}),
        }

    # Save split document membership for integrity tests
    membership = {k: sorted(list(v)) for k, v in split_docs.items()}
    (out_root / "processed" / "split_doc_ids.json").write_text(
        json.dumps(membership, indent=2), encoding="utf-8"
    )
    summary["split_doc_ids"] = "processed/split_doc_ids.json"
    if area_stats:
        summary["tamper_area"] = {
            "mean": float(np.mean(area_stats)),
            "median": float(np.median(area_stats)),
            "min": float(np.min(area_stats)),
            "max": float(np.max(area_stats)),
        }
    (out_root / "processed" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Dataset written to %s", out_root / "processed")
    return summary


def main() -> None:
    raise SystemExit("Use scripts/prepare_data.py")


if __name__ == "__main__":
    main()
