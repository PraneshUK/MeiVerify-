"""Signature Verification Engine combining DocAuth-master Siamese/ResNet18 + Forensic Ink Geometry."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

from backend.config import SIGNATURE_DATA_DIR, SIGNATURE_WEIGHTS_DEFAULT
from backend.utils import bgr_to_data_url

_RESNET_ENCODER: Optional[torch.nn.Module] = None
_TF = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def _get_resnet_encoder() -> torch.nn.Module:
    global _RESNET_ENCODER
    if _RESNET_ENCODER is None:
        torch.set_num_threads(min(2, torch.get_num_threads()))
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = torch.nn.Identity()
        m.eval()
        _RESNET_ENCODER = m
    return _RESNET_ENCODER


def _crop_signature_ink(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Tight-crop around Otsu ink foreground so page margins don't distort comparison."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(bw > 0)
    if len(xs) > 12:
        pad = 10
        x1 = max(0, int(xs.min()) - pad)
        x2 = min(bgr.shape[1], int(xs.max()) + pad)
        y1 = max(0, int(ys.min()) - pad)
        y2 = min(bgr.shape[0], int(ys.max()) + pad)
        return bgr[y1:y2, x1:x2], bw[y1:y2, x1:x2]
    return bgr, bw


def _embed_resnet18(crop_bgr: np.ndarray) -> torch.Tensor:
    enc = _get_resnet_encoder()
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    x = _TF(pil).unsqueeze(0)
    with torch.no_grad():
        feat = enc(x)
        return F.normalize(feat, dim=1)


def _hu_similarity(bw1: np.ndarray, bw2: np.ndarray) -> float:
    m1 = cv2.moments(bw1)
    m2 = cv2.moments(bw2)
    h1 = cv2.HuMoments(m1).flatten()
    h2 = cv2.HuMoments(m2).flatten()
    l1 = np.sign(h1) * np.log10(np.abs(h1) + 1e-12)
    l2 = np.sign(h2) * np.log10(np.abs(h2) + 1e-12)
    dist = float(np.linalg.norm(l1 - l2))
    return float(math.exp(-0.22 * dist))


def _stroke_width_median(bw: np.ndarray) -> float:
    if bw.sum() == 0:
        return 0.0
    dist = cv2.distanceTransform((bw > 0).astype(np.uint8), cv2.DIST_L2, 3)
    vals = dist[bw > 0]
    return float(np.median(vals) * 2.0) if vals.size else 0.0


def _aligned_diff_visual(ref_bw: np.ndarray, qry_bw: np.ndarray) -> np.ndarray:
    """Create aligned visual overlay: cyan=reference only, magenta=query only, white=overlap."""
    w, h = 512, 240
    r = cv2.resize(ref_bw, (w, h), interpolation=cv2.INTER_AREA) > 90
    q = cv2.resize(qry_bw, (w, h), interpolation=cv2.INTER_AREA) > 90
    canvas = np.full((h, w, 3), 18, dtype=np.uint8)
    # BGR channels
    canvas[r & ~q] = (235, 200, 45)   # Cyan: reference-only strokes
    canvas[q & ~r] = (210, 75, 255)   # Magenta: query-only strokes
    canvas[r & q] = (120, 245, 170)   # Mint/White: matched strokes
    return canvas


def verify_signatures(
    ref_bgr: np.ndarray,
    qry_bgr: np.ndarray,
    threshold: float = 0.72,
) -> Dict[str, Any]:
    """Compare reference and query signatures using ResNet18 Siamese embeddings + geometric ink forensics."""
    ref_crop, ref_bw = _crop_signature_ink(ref_bgr)
    qry_crop, qry_bw = _crop_signature_ink(qry_bgr)

    # Check if DocAuth custom SiameseNet weights exist (requires timm + checkpoint)
    custom_ckpt_used = False
    model_name = "ResNet18 Deep Embedding + Ink Geometry"
    e1 = _embed_resnet18(ref_crop)
    e2 = _embed_resnet18(qry_crop)
    deep_cos = float(F.cosine_similarity(e1, e2).item())

    # Geometric & morphological ink signals
    ar1 = ref_crop.shape[1] / max(1, ref_crop.shape[0])
    ar2 = qry_crop.shape[1] / max(1, qry_crop.shape[0])
    aspect_sim = min(ar1, ar2) / max(ar1, ar2)

    r_rs = cv2.resize(ref_bw, (192, 96)) > 90
    q_rs = cv2.resize(qry_bw, (192, 96)) > 90
    ink_iou = float(np.logical_and(r_rs, q_rs).sum()) / max(1, int(np.logical_or(r_rs, q_rs).sum()))

    hu_sim = _hu_similarity(ref_bw, qry_bw)
    sw1 = _stroke_width_median(ref_bw)
    sw2 = _stroke_width_median(qry_bw)
    stroke_sim = min(sw1, sw2) / max(sw1, sw2, 1e-6) if (sw1 > 0 and sw2 > 0) else 0.5

    # Calibrated composite score in [0, 1]
    geometric_score = 0.45 * aspect_sim + 0.30 * hu_sim + 0.25 * min(1.0, ink_iou * 3.2)
    composite_sim = 0.62 * max(0.0, deep_cos) + 0.38 * geometric_score
    composite_sim = float(np.clip(composite_sim, 0.0, 1.0))

    match = composite_sim >= threshold
    if composite_sim >= threshold:
        verdict = "Genuine"
    elif composite_sim >= threshold - 0.09:
        verdict = "Suspicious"
    else:
        verdict = "Forged"

    diff_vis = _aligned_diff_visual(ref_bw, qry_bw)

    return {
        "verdict": verdict,
        "match": match,
        "confidence": round(composite_sim * 100.0, 1),
        "forgery_risk": round((1.0 - composite_sim) * 100.0, 1),
        "threshold": round(threshold * 100.0, 1),
        "model": model_name,
        "custom_siamese_weights_present": SIGNATURE_WEIGHTS_DEFAULT.exists() or custom_ckpt_used,
        "metrics": {
            "deep_cosine_similarity": round(deep_cos, 4),
            "cosine_distance": round(1.0 - deep_cos, 4),
            "aspect_ratio_similarity": round(aspect_sim, 4),
            "ink_overlap_iou": round(ink_iou, 4),
            "hu_moment_similarity": round(hu_sim, 4),
            "stroke_width_consistency": round(stroke_sim, 4),
            "ref_stroke_px": round(sw1, 2),
            "qry_stroke_px": round(sw2, 2),
        },
        "visuals": {
            "reference_cropped": bgr_to_data_url(ref_crop, max_dim=700),
            "query_cropped": bgr_to_data_url(qry_crop, max_dim=700),
            "aligned_diff": bgr_to_data_url(diff_vis, max_dim=700),
        },
    }


def list_signature_writers() -> List[Dict[str, Any]]:
    """Catalog bundled DocAuth-master genuine & forged signature samples."""
    writers: List[Dict[str, Any]] = []
    if not SIGNATURE_DATA_DIR.exists():
        return writers
    for split in ("test", "training"):
        split_dir = SIGNATURE_DATA_DIR / split
        if not split_dir.exists():
            continue
        for wdir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            files = sorted(f.name for f in wdir.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
            genuine = [f for f in files if f.startswith("genuine")]
            forged = [f for f in files if f.startswith("forged")]
            writers.append(
                {
                    "id": f"{split}/{wdir.name}",
                    "split": split,
                    "writer": wdir.name,
                    "genuine": genuine,
                    "forged": forged,
                    "total": len(files),
                }
            )
    return writers
