"""Plot degradation curves from robustness JSON results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from docverify.utils.config import REPO_ROOT


def load_all(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_degradation_curves(all_results: Dict[str, Any], out_dir: Path) -> List[Path]:
    """One figure per model: AUC vs severity index for each family."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []

    for exp, res in all_results.items():
        if "error" in res or "clean" not in res:
            continue
        clean_auc = res["clean"].get("auc")
        # group by family
        by_family: Dict[str, List[tuple]] = defaultdict(list)
        for label, m in (res.get("perturbations") or {}).items():
            fam = m.get("family") or label.split("[")[0]
            auc = m.get("auc")
            if auc is None or auc != auc:
                continue
            by_family[fam].append((label, float(auc)))

        n_fam = max(len(by_family), 1)
        ncols = 3
        nrows = int(np.ceil(n_fam / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows), squeeze=False)
        axes_flat = axes.ravel()

        for ax_i, (fam, points) in enumerate(sorted(by_family.items())):
            ax = axes_flat[ax_i]
            # keep config order
            xs = list(range(len(points)))
            ys = [p[1] for p in points]
            labels = [p[0].split("[")[-1].rstrip("]") if "[" in p[0] else p[0] for p in points]
            ax.plot(xs, ys, "o-", color="steelblue", label="perturbed")
            if clean_auc == clean_auc:
                ax.axhline(clean_auc, color="green", ls="--", label=f"clean={clean_auc:.3f}")
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
            ax.set_ylabel("AUC")
            ax.set_title(fam)
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)

        for j in range(len(by_family), len(axes_flat)):
            axes_flat[j].axis("off")

        wc = res.get("worst_case") or {}
        fig.suptitle(
            f"{exp} — degradation curves"
            + (f" | worst: {wc.get('label')} AUC={wc.get('auc')}" if wc else ""),
            fontsize=11,
        )
        fig.tight_layout()
        p = out_dir / f"degradation_{exp}.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)

    # Summary: worst-case gap bar chart across models
    fig, ax = plt.subplots(figsize=(8, 4))
    names, clean, worst, gaps = [], [], [], []
    for exp, res in all_results.items():
        if "clean" not in res:
            continue
        names.append(exp)
        clean.append(float(res["clean"].get("auc") or 0))
        w = res.get("worst_case") or {}
        worst.append(float(w.get("auc") or 0))
        gaps.append(float(w.get("gap_from_clean") or 0))
    x = np.arange(len(names))
    wbar = 0.35
    ax.bar(x - wbar / 2, clean, wbar, label="clean AUC")
    ax.bar(x + wbar / 2, worst, wbar, label="worst-case AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUC")
    ax.set_title("Clean vs worst-case perturbed AUC")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p = out_dir / "clean_vs_worst_auc.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(p)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="artifacts/logs/robustness/all_models.json",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/figures/robustness",
    )
    args = parser.parse_args()
    inp = Path(args.input)
    if not inp.is_absolute():
        inp = REPO_ROOT / inp
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    data = load_all(inp)
    paths = plot_degradation_curves(data, out_dir)
    print("Wrote:")
    for p in paths:
        print(" ", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
