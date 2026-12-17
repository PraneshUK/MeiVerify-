"""Select image-level τ on validation to hit target FPR."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def select_threshold_at_fpr(
    scores: np.ndarray,
    labels: np.ndarray,
    target_fpr: float = 0.01,
) -> Dict[str, float]:
    """Choose the lowest threshold such that FPR <= target among authentic scores.

    scores: higher = more likely tampered.
    labels: 1 = tampered, 0 = authentic.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    auth = scores[labels == 0]
    tamp = scores[labels == 1]
    if len(auth) == 0:
        return {"tau": 0.5, "fpr": float("nan"), "tpr": float("nan"), "target_fpr": target_fpr}

    # Sort unique scores descending; evaluate FPR
    candidates = np.unique(scores)
    best_tau = float(candidates.max() + 1e-6)
    best_tpr = 0.0
    best_fpr = 0.0
    for tau in sorted(candidates):
        fpr = float((auth >= tau).mean()) if len(auth) else 0.0
        tpr = float((tamp >= tau).mean()) if len(tamp) else 0.0
        if fpr <= target_fpr:
            # among those meeting FPR, maximize TPR; prefer lower tau for more recall
            if tpr >= best_tpr:
                best_tpr = tpr
                best_fpr = fpr
                best_tau = float(tau)
    # If nothing meets target FPR, take quantile of authentic scores
    if best_tpr == 0.0 and best_tau == float(candidates.max() + 1e-6):
        best_tau = float(np.quantile(auth, 1.0 - target_fpr))
        best_fpr = float((auth >= best_tau).mean())
        best_tpr = float((tamp >= best_tau).mean()) if len(tamp) else 0.0

    return {
        "tau": best_tau,
        "fpr": best_fpr,
        "tpr": best_tpr,
        "target_fpr": float(target_fpr),
    }
