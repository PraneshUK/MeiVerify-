"""Compression-metadata shortcut probe (§5.6).

Train a classifier on non-pixel features only. If AUC is high, the synthetic
generator leaks double-compression cues and must be fixed before training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from docverify.data.datasets import load_manifest
from docverify.data.synthesize import estimate_jpeg_quality_proxy
from docverify.utils.logging import get_logger
from docverify.utils.seed import seed_everything

logger = get_logger(__name__)

FEATURE_KEYS = [
    "file_size_q70",
    "size_ratio_30_90",
    "size_ratio_50_90",
    "lap_var",
    "mean_luma",
    "std_luma",
    "pixels",
    "aspect",
]


def _features_for_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    feats = estimate_jpeg_quality_proxy(rgb)
    # also include on-disk file size
    file_size = float(path.stat().st_size)
    vec = [feats[k] for k in FEATURE_KEYS] + [file_size, feats["file_size_q70"] / max(file_size, 1.0)]
    return np.asarray(vec, dtype=np.float64)


def run_shortcut_probe(
    data_root: Path,
    split: str = "train",
    max_samples: int = 1500,
    seed: int = 42,
    out_path: Path | None = None,
) -> Dict[str, Any]:
    seed_everything(seed)
    rows = load_manifest(data_root / "processed" / split / "manifest.jsonl")
    if len(rows) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(rows), size=max_samples, replace=False)
        rows = [rows[i] for i in idx]

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    for r in rows:
        X_list.append(_features_for_image(data_root / r["image_path"]))
        y_list.append(int(r["label"]))

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list)
    if len(np.unique(y)) < 2:
        result = {"auc": float("nan"), "ap": float("nan"), "error": "single class"}
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(max_iter=500, random_state=seed, class_weight="balanced"),
                ),
            ]
        )
        clf.fit(Xtr, ytr)
        proba = clf.predict_proba(Xte)[:, 1]
        auc = float(roc_auc_score(yte, proba))
        ap = float(average_precision_score(yte, proba))
        result = {
            "auc": auc,
            "ap": ap,
            "n_samples": int(len(y)),
            "n_test": int(len(yte)),
            "split": split,
            "seed": seed,
            "features": FEATURE_KEYS + ["disk_file_size", "size_q70_over_disk"],
            "verdict": (
                "FAIL — generator likely leaks compression cues; fix before training"
                if auc >= 0.70
                else "PASS — compression-metadata probe cannot separate classes well"
            ),
            "threshold_auc": 0.70,
        }
        logger.info("Shortcut probe AUC=%.4f AP=%.4f → %s", auc, ap, result["verdict"])

    if out_path is None:
        out_path = data_root / "processed" / "shortcut_probe.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
