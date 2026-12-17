"""AUC, AP, IoU, F1, calibration helpers."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_iou(pred: np.ndarray, target: np.ndarray, thr: float = 0.5) -> float:
    p = pred.reshape(-1) >= thr
    t = target.reshape(-1) >= 0.5
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter / union)


def binary_f1(pred: np.ndarray, target: np.ndarray, thr: float = 0.5) -> float:
    p = pred.reshape(-1) >= thr
    t = target.reshape(-1) >= 0.5
    tp = np.logical_and(p, t).sum()
    fp = np.logical_and(p, ~t).sum()
    fn = np.logical_and(~p, t).sum()
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    return float(2 * prec * rec / (prec + rec + 1e-8))


def image_auc_ap(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    labels = labels.astype(np.int32)
    if len(np.unique(labels)) < 2:
        return {"auc": float("nan"), "ap": float("nan")}
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }


def pixel_metrics(
    prob_maps: np.ndarray,
    mask_maps: np.ndarray,
    thr: float = 0.5,
) -> Dict[str, float]:
    """prob_maps/mask_maps: (N,H,W) or list-like stacked."""
    ious, f1s = [], []
    for p, m in zip(prob_maps, mask_maps):
        # only score images that have GT positive or pred positive
        ious.append(binary_iou(p, m, thr=thr))
        f1s.append(binary_f1(p, m, thr=thr))
    return {
        "pixel_iou": float(np.mean(ious)) if ious else float("nan"),
        "pixel_f1": float(np.mean(f1s)) if f1s else float("nan"),
    }


def best_pixel_threshold(
    prob_maps: np.ndarray,
    mask_maps: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, float]]:
    if thresholds is None:
        thresholds = np.linspace(0.1, 0.9, 17)
    best_t, best = 0.5, {"pixel_f1": -1.0}
    for t in thresholds:
        m = pixel_metrics(prob_maps, mask_maps, thr=float(t))
        if m["pixel_f1"] > best["pixel_f1"]:
            best = m
            best_t = float(t)
    best["threshold"] = best_t
    return best_t, best
