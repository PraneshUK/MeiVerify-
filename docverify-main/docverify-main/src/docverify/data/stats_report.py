"""Dataset statistics report + sanity grid of synthetic samples."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from docverify.data.datasets import load_manifest
from docverify.utils.logging import get_logger

logger = get_logger(__name__)


def _overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = image.copy()
    m = mask > 0
    color = np.array([255, 40, 40], dtype=np.float32)
    out[m] = (out[m].astype(np.float32) * (1 - alpha) + color * alpha).astype(np.uint8)
    # Contour for clarity
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 2)
    return out


def collect_stats(data_root: Path) -> Dict[str, Any]:
    stats: Dict[str, Any] = {"splits": {}}
    all_areas: List[float] = []
    all_res: List[Tuple[int, int]] = []
    for split in ("train", "val", "test"):
        man = data_root / "processed" / split / "manifest.jsonl"
        if not man.exists():
            continue
        rows = load_manifest(man)
        labels = Counter(r["label"] for r in rows)
        types = Counter(r.get("manip_type", "?") for r in rows)
        heights, widths, areas = [], [], []
        for r in rows:
            heights.append(r.get("height", 0))
            widths.append(r.get("width", 0))
            if r["label"] == 1:
                # compute from mask if needed
                mp = data_root / r["mask_path"]
                mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    frac = float((mask > 127).mean())
                    areas.append(frac)
                    all_areas.append(frac)
            all_res.append((r.get("height", 0), r.get("width", 0)))
        stats["splits"][split] = {
            "n": len(rows),
            "class_balance": {str(k): int(v) for k, v in labels.items()},
            "manip_types": dict(types),
            "resolution": {
                "h_mean": float(np.mean(heights)) if heights else 0,
                "w_mean": float(np.mean(widths)) if widths else 0,
                "h_min": int(np.min(heights)) if heights else 0,
                "h_max": int(np.max(heights)) if heights else 0,
            },
            "tamper_area_frac": {
                "mean": float(np.mean(areas)) if areas else 0,
                "median": float(np.median(areas)) if areas else 0,
                "min": float(np.min(areas)) if areas else 0,
                "max": float(np.max(areas)) if areas else 0,
            },
        }
    stats["global_tamper_area_n"] = len(all_areas)
    return stats


def plot_dataset_stats(data_root: Path, out_path: Path) -> Path:
    stats = collect_stats(data_root)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Class balance per split
    ax = axes[0, 0]
    splits = list(stats["splits"].keys())
    auth = [stats["splits"][s]["class_balance"].get("0", 0) for s in splits]
    tamp = [stats["splits"][s]["class_balance"].get("1", 0) for s in splits]
    x = np.arange(len(splits))
    ax.bar(x - 0.2, auth, 0.4, label="authentic")
    ax.bar(x + 0.2, tamp, 0.4, label="tampered")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_title("Class balance")
    ax.legend()

    # Manip type distribution (train)
    ax = axes[0, 1]
    train_types = stats["splits"].get("train", {}).get("manip_types", {})
    if train_types:
        labels = list(train_types.keys())
        vals = [train_types[k] for k in labels]
        ax.barh(labels, vals)
        ax.set_title("Train manip types")
    else:
        ax.set_title("Train manip types (empty)")

    # Resolution scatter from train manifests
    ax = axes[1, 0]
    man = data_root / "processed" / "train" / "manifest.jsonl"
    hs, ws = [], []
    if man.exists():
        for r in load_manifest(man)[:2000]:
            hs.append(r.get("height", 0))
            ws.append(r.get("width", 0))
    if hs:
        ax.scatter(ws, hs, s=8, alpha=0.4)
        ax.set_xlabel("width")
        ax.set_ylabel("height")
        ax.set_title("Resolution distribution (train sample)")
    else:
        ax.set_title("Resolution (no data)")

    # Tamper area histogram
    ax = axes[1, 1]
    areas = []
    for split in ("train", "val", "test"):
        man = data_root / "processed" / split / "manifest.jsonl"
        if not man.exists():
            continue
        for r in load_manifest(man):
            if r["label"] != 1:
                continue
            mask = cv2.imread(str(data_root / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                areas.append(float((mask > 127).mean()))
    if areas:
        ax.hist(areas, bins=40, color="steelblue", edgecolor="white")
        ax.set_xlabel("tampered area fraction")
        ax.set_title(f"Tamper region area (n={len(areas)})")
    else:
        ax.set_title("Tamper area (no data)")

    fig.suptitle("DocVerify dataset statistics", fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

    stats_path = out_path.with_suffix(".json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Wrote %s and %s", out_path, stats_path)
    return out_path


def plot_sample_grid(
    data_root: Path,
    out_path: Path,
    n: int = 16,
    split: str = "train",
    seed: int = 42,
    prefer_tampered: bool = True,
) -> Path:
    """16-sample grid: image | image+mask contour — Phase 1 verification gate.

    Contour-only overlay (no solid red fill) so fakes are judged on pixel realism.
    """
    man = data_root / "processed" / split / "manifest.jsonl"
    rows = load_manifest(man)
    if prefer_tampered:
        # Balanced types for the gate review
        by_type: Dict[str, List] = {}
        for r in rows:
            if r["label"] == 1:
                by_type.setdefault(r.get("manip_type", "?"), []).append(r)
        pool = []
        rng = np.random.default_rng(seed)
        types = list(by_type.keys()) or ["?"]
        per = max(1, n // max(len(types), 1))
        for t in types:
            choices = by_type.get(t, [])
            if not choices:
                continue
            take = min(per, len(choices))
            sel = rng.choice(len(choices), size=take, replace=False)
            pool.extend(choices[int(i)] for i in sel)
        if len(pool) < n:
            rest = [r for r in rows if r["label"] == 1 and r not in pool]
            if rest:
                extra = rng.choice(len(rest), size=min(n - len(pool), len(rest)), replace=False)
                pool.extend(rest[int(i)] for i in extra)
        if not pool:
            pool = rows
        # truncate / shuffle
        rng.shuffle(pool)
        pool = pool[:n]
        samples = pool
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
        samples = [rows[int(j)] for j in idx]

    cols = 4
    rows_n = int(np.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(15, 3.8 * rows_n))
    axes = np.array(axes).reshape(-1)

    for ax_i, r in enumerate(samples):
        img = cv2.cvtColor(cv2.imread(str(data_root / r["image_path"])), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(data_root / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8)
        # Contour-only so the actual pixels remain visible
        vis = img.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 220, 0), 2)
        # light hatch on mask interior at low alpha
        tint = vis.astype(np.float32)
        m = mask > 0
        tint[m] = tint[m] * 0.85 + np.array([40, 200, 40], dtype=np.float32) * 0.15
        vis = np.clip(tint, 0, 255).astype(np.uint8)
        axes[ax_i].imshow(vis)
        axes[ax_i].set_title(f"{r.get('manip_type','?')}\n{r['sample_id']}", fontsize=8)
        axes[ax_i].axis("off")

    for k in range(len(samples), len(axes)):
        axes[k].axis("off")

    fig.suptitle(
        "Synthetic tamper sanity grid (green contour = GT mask; judge pixel realism)",
        fontsize=12,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    logger.info("Wrote sample grid: %s", out_path)
    return out_path
