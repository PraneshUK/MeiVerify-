"""Synthetic Tamper Sandbox & Robustness Perturbation Lab powered by docverify-main."""

from __future__ import annotations

import io
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image

from backend.config import DOCVERIFY_ROOT
from backend.engines.forensics_engine import (
    check_forensic_validity,
    compute_ela,
    compute_srm_residuals,
)
from backend.utils import bgr_to_data_url, gray_to_heatmap_bgr, make_thumbnail_data_url, overlay_heatmap_bgr

# Import docverify's authentic_docs, synthesize, and perturbations cleanly
_DOCVERIFY_SRC = str(DOCVERIFY_ROOT / "src")
if _DOCVERIFY_SRC not in sys.path:
    sys.path.insert(0, _DOCVERIFY_SRC)

from docverify.data.authentic_docs import generate_authentic_document  # noqa: E402
from docverify.data.synthesize import (  # noqa: E402
    estimate_jpeg_quality_proxy,
    jpeg_recompress as synth_jpeg_recompress,
    manip_copy_move,
    manip_erasure,
    manip_splice,
    manip_text_replace,
)
from docverify.eval.perturbations import PERTURBATION_OPS, apply_perturbation  # noqa: E402


def _rgb_to_jpeg_bytes(rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def generate_synthetic_tamper_sample(
    seed: int = 42,
    manip_type: str = "text_replace",
    final_jpeg_quality: int = 82,
    base_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Generate an authentic procedural form (or tamper an uploaded image) and produce tamper + GT mask + forensics."""
    rng = random.Random(int(seed))

    if base_rgb is None:
        base_rgb, boxes, fields = generate_authentic_document(f"DOC-{seed:04d}", rng, size=(880, 1180))
        # Annotate field boxes with kind="field_value" compatibility
        box_list = [{"x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"], "kind": "field_value"} for b in boxes]
    else:
        box_list = None
        fields = {}

    donor_rgb, _, _ = generate_authentic_document(f"DONOR-{seed + 17:04d}", random.Random(seed + 17), size=(880, 1180))

    if manip_type == "copy_move":
        res = manip_copy_move(base_rgb, rng, boxes=box_list)
    elif manip_type == "splice":
        res = manip_splice(base_rgb, donor_rgb, rng, boxes=box_list)
    elif manip_type == "erasure":
        res = manip_erasure(base_rgb, rng, boxes=box_list)
    else:
        res = manip_text_replace(base_rgb, rng, boxes=box_list)

    safe_q = max(10, min(int(final_jpeg_quality), 100))
    tampered_rgb = synth_jpeg_recompress(res.image, quality=safe_q)

    base_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    tampered_bgr = cv2.cvtColor(tampered_rgb, cv2.COLOR_RGB2BGR)
    mask_f = res.mask.astype(np.float32)

    ela_bgr, ela_scalar, ela_score = compute_ela(tampered_bgr, quality=90, scale=15.0)
    srm_comb, _ = compute_srm_residuals(tampered_bgr)
    gt_overlay = overlay_heatmap_bgr(tampered_bgr, mask_f, alpha=0.45, colormap=cv2.COLORMAP_AUTUMN)
    shortcut_features = estimate_jpeg_quality_proxy(tampered_rgb)

    return {
        "manip_type": res.manip_type,
        "region_area_pct": round(float(res.region_area_frac) * 100.0, 3),
        "final_jpeg_quality": safe_q,
        "meta": res.meta,
        "fields": fields,
        "ela_score": ela_score,
        "srm_mean": round(float(srm_comb.mean()), 4),
        "shortcut_probe": {k: round(float(v), 4) for k, v in shortcut_features.items()},
        "visuals": {
            "authentic": bgr_to_data_url(base_bgr, max_dim=1000, fmt="JPEG"),
            "tampered": bgr_to_data_url(tampered_bgr, max_dim=1000, fmt="JPEG"),
            "gt_mask": bgr_to_data_url(gray_to_heatmap_bgr(mask_f, cv2.COLORMAP_BONE), max_dim=1000),
            "gt_overlay": bgr_to_data_url(gt_overlay, max_dim=1000),
            "ela": bgr_to_data_url(ela_bgr, max_dim=1000),
            "srm": bgr_to_data_url(gray_to_heatmap_bgr(srm_comb, cv2.COLORMAP_VIRIDIS), max_dim=1000),
        },
        "thumbnail_url": make_thumbnail_data_url(tampered_bgr),
    }


def apply_perturbation_stress(
    raw_bytes: bytes,
    image_bgr: np.ndarray,
    perturbation: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply a docverify robustness perturbation and quantify forensic degradation."""
    if perturbation not in PERTURBATION_OPS:
        raise ValueError(f"Unsupported perturbation '{perturbation}'. Valid: {sorted(PERTURBATION_OPS.keys())}")

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    perturbed_rgb = apply_perturbation(rgb, perturbation, params)
    perturbed_bgr = cv2.cvtColor(perturbed_rgb, cv2.COLOR_RGB2BGR)

    # Encode perturbed image according to perturbation type (clamping numeric params safely)
    safe_params = dict(params or {})
    if perturbation == "jpeg_recompress":
        q = max(10, min(int(safe_params.get("quality", 75)), 100))
        safe_params["quality"] = q
        pert_bytes = _rgb_to_jpeg_bytes(perturbed_rgb, quality=q)
    elif perturbation == "realistic_upload":
        q = max(10, min(int(safe_params.get("jpeg_quality", 60)), 100))
        safe_params["jpeg_quality"] = q
        pert_bytes = _rgb_to_jpeg_bytes(perturbed_rgb, quality=q)
    else:
        pert_bytes = _rgb_to_jpeg_bytes(perturbed_rgb, quality=85)

    # Compare before vs after forensic metrics
    ela_before_bgr, ela_before_sc, ela_before_score = compute_ela(image_bgr, quality=90, scale=15.0)
    ela_after_bgr, ela_after_sc, ela_after_score = compute_ela(perturbed_bgr, quality=90, scale=15.0)
    srm_before, _ = compute_srm_residuals(image_bgr)
    srm_after, _ = compute_srm_residuals(perturbed_bgr)

    gate_before = check_forensic_validity(raw_bytes, image_bgr, ela_before_sc)
    gate_after = check_forensic_validity(pert_bytes, perturbed_bgr, ela_after_sc)
    shortcut = estimate_jpeg_quality_proxy(perturbed_rgb)

    return {
        "perturbation": perturbation,
        "params": params,
        "before": {
            "ela_score": ela_before_score,
            "srm_mean": round(float(srm_before.mean()), 4),
            "gate": gate_before,
        },
        "after": {
            "ela_score": ela_after_score,
            "srm_mean": round(float(srm_after.mean()), 4),
            "gate": gate_after,
            "shortcut_probe": {k: round(float(v), 4) for k, v in shortcut.items()},
        },
        "deltas": {
            "ela_score_delta": round(ela_after_score - ela_before_score, 5),
            "srm_mean_delta": round(float(srm_after.mean() - srm_before.mean()), 4),
            "blockiness_delta": round(gate_after["blockiness"] - gate_before["blockiness"], 4),
            "ela_p99_delta": round(gate_after["ela_p99"] - gate_before["ela_p99"], 4),
        },
        "visuals": {
            "original": bgr_to_data_url(image_bgr, max_dim=1000),
            "perturbed": bgr_to_data_url(perturbed_bgr, max_dim=1000),
            "ela_before": bgr_to_data_url(ela_before_bgr, max_dim=1000),
            "ela_after": bgr_to_data_url(ela_after_bgr, max_dim=1000),
            "srm_before": bgr_to_data_url(gray_to_heatmap_bgr(srm_before, cv2.COLORMAP_VIRIDIS), max_dim=1000),
            "srm_after": bgr_to_data_url(gray_to_heatmap_bgr(srm_after, cv2.COLORMAP_VIRIDIS), max_dim=1000),
        },
    }
