"""Mine hard failures for FAILURE_ANALYSIS.md (Phase 3).

Loads dual_stream (or chosen) checkpoint, evaluates clean + worst perturbation,
saves qualitative grids of false negatives / low-IoU localization cases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from docverify.data.transforms import build_eval_transform
from docverify.eval.metrics import binary_f1, binary_iou
from docverify.eval.perturbations import apply_perturbation
from docverify.eval.robustness import (
    MODELS,
    RobustnessDataset,
    _rgb_list_to_tensor,
    load_checkpoint,
    predict_batch,
)
from docverify.models.detector import build_model
from docverify.utils.config import REPO_ROOT, load_config, load_dotenv_if_present
from docverify.utils.logging import get_logger
from docverify.utils.seed import seed_everything

logger = get_logger(__name__)


def collect_cases(
    model: torch.nn.Module,
    data_root: Path,
    crop: int,
    device: torch.device,
    has_seg: bool,
    pert: Optional[Tuple[str, Dict[str, Any]]] = None,
    pixel_thr: float = 0.6,
    max_samples: int = 200,
) -> List[Dict[str, Any]]:
    tf = build_eval_transform(crop)
    ds = RobustnessDataset(data_root, "test", transform=tf, as_tensor=False)
    ds.records = ds.records[:max_samples]
    cases: List[Dict[str, Any]] = []

    for i in range(len(ds)):
        sample = ds[i]
        rgb = sample["raw_rgb"]
        if pert is not None:
            rgb = apply_perturbation(rgb, pert[0], pert[1], seed=42 + i)
        img_t = _rgb_list_to_tensor([rgb])
        prob, seg = predict_batch(model, img_t, device, has_seg=has_seg)
        label = int(sample["label"].item())
        score = float(prob[0])
        mask = sample["mask"].numpy()
        seg_map = seg[0] if seg is not None else None
        iou = f1 = float("nan")
        if seg_map is not None and mask.max() > 0.5:
            iou = binary_iou(seg_map, mask, thr=pixel_thr)
            f1 = binary_f1(seg_map, mask, thr=pixel_thr)

        # taxonomy
        if label == 1 and score < 0.5:
            kind = "false_negative"
        elif label == 0 and score >= 0.5:
            kind = "false_positive"
        elif label == 1 and seg_map is not None and f1 == f1 and f1 < 0.3:
            kind = "poor_localization"
        else:
            kind = "ok"

        cases.append(
            {
                "sample_id": sample["sample_id"],
                "label": label,
                "score": score,
                "kind": kind,
                "iou": iou,
                "f1": f1,
                "rgb": rgb,
                "mask": mask,
                "seg": seg_map,
                "manip_type": sample.get("manip_type"),
            }
        )
    return cases


def save_grid(cases: List[Dict[str, Any]], out_path: Path, title: str, n: int = 8) -> None:
    if not cases:
        logger.warning("No cases for %s", title)
        return
    cases = cases[:n]
    fig, axes = plt.subplots(len(cases), 3, figsize=(9, 2.6 * len(cases)))
    if len(cases) == 1:
        axes = np.array([axes])
    for row, c in enumerate(cases):
        axes[row, 0].imshow(c["rgb"])
        axes[row, 0].set_title(f"{c['sample_id']} score={c['score']:.2f}", fontsize=8)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(c["mask"], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title("GT mask", fontsize=8)
        axes[row, 1].axis("off")
        if c["seg"] is not None:
            axes[row, 2].imshow(c["seg"], cmap="magma", vmin=0, vmax=1)
            axes[row, 2].set_title(f"pred f1={c['f1']:.2f}", fontsize=8)
        else:
            axes[row, 2].text(0.5, 0.5, "no seg head", ha="center")
        axes[row, 2].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    logger.info("Wrote %s", out_path)


def write_failure_md(
    stats: Dict[str, Any],
    worst_pert: Dict[str, Any],
    out_path: Path,
    figure_paths: List[str],
) -> None:
    lines = [
        "# Failure Analysis",
        "",
        "> Generated from real evaluation errors (Phase 3). Numbers from scripts under `artifacts/logs/`.",
        "",
        "## Setup",
        "",
        f"- Model: `{stats.get('experiment')}`",
        f"- Checkpoint: `{stats.get('checkpoint')}`",
        f"- Test samples mined: {stats.get('n_cases')}",
        "",
        "## Worst-performing perturbation",
        "",
        f"**{worst_pert.get('label', 'n/a')}**",
        "",
        f"- Clean AUC: **{worst_pert.get('clean_auc')}**",
        f"- Perturbed AUC: **{worst_pert.get('auc')}**",
        f"- Gap: **{worst_pert.get('gap')}**",
        f"- Perturbed pixel-F1: **{worst_pert.get('pixel_f1')}**",
        "",
        "### Mechanism (hypothesis)",
        "",
        worst_pert.get(
            "mechanism",
            "See discussion below.",
        ),
        "",
        "## Error counts (clean eval subset)",
        "",
        f"| Kind | Count |",
        f"|------|------:|",
    ]
    for k, v in (stats.get("kind_counts") or {}).items():
        lines.append(f"| {k} | {v} |")
    lines.extend(
        [
            "",
            "## Qualitative grids",
            "",
        ]
    )
    for p in figure_paths:
        lines.append(f"- `{p}`")
    lines.extend(
        [
            "",
            "## What we'd try next (2 weeks)",
            "",
            "1. **Print–scan / blur-aware augmentation** during training (mild rotation, paper texture, Gaussian/motion blur) — currently only JPEG + light noise are strong in train augs.",
            "2. **ELA/DCT third stream** (Phase 3.5) targeting recompression and multi-generation JPEG.",
            "3. **Multi-scale tile inference** at test time so small tampers survive downscale/screenshot paths.",
            "4. **Brightness-robust normalization** (per-image histogram matching or learned illumination invariance) — bright+contrast shifts hurt AUC hard.",
            "5. Collect a small real forgery set (IMD2020/Coverage) for cross-dataset transfer measurement.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_path)


def mechanism_for(label: str) -> str:
    lab = label.lower()
    if "print_scan" in lab:
        return (
            "Print–scan combines geometric warp, paper texture, and moiré resampling. "
            "High-frequency noise-stream cues (SRM/Bayar) and JPEG-block artifacts are scrambled; "
            "the RGB stream also loses sharp blending seams. This is the classic domain shift "
            "between digital splicing and physically re-captured documents."
        )
    if "blur" in lab or "gaussian" in lab or "motion" in lab:
        return (
            "Blur wipes the high-frequency residual evidence the noise stream is designed to see. "
            "Edges of splices and text-replace boundaries become soft, so both localization and "
            "image-level top-k pooling degrade."
        )
    if "downscale" in lab or "screenshot" in lab or "realistic_upload" in lab:
        return (
            "Downsampling aliases away sub-pixel resampling/JPEG cues. After upscale, the image "
            "looks plausible to a human but forensic traces are gone — exactly the failure mode "
            "warned about when training on downsized ImageNet-style inputs."
        )
    if "brightness" in lab or "contrast" in lab:
        return (
            "Global photometric shifts move the RGB backbone into an under-trained intensity "
            "regime; if train-time brightness jitter is milder than ±30%, decision scores drift."
        )
    if "jpeg" in lab:
        return (
            "Aggressive JPEG (q≤45) re-quantizes coefficients and can both hide and fabricate "
            "block artifacts. Our matched recompression training helps, but extreme qualities "
            "still move outside the training quality distribution."
        )
    return (
        "Perturbation destroys or distorts the high-frequency / photometric statistics the "
        "detector relies on for localization and scoring."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="dual_stream")
    parser.add_argument("--profile", default="t4")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument(
        "--robustness-json",
        default="artifacts/logs/robustness/all_models.json",
    )
    args = parser.parse_args()
    load_dotenv_if_present()
    seed_everything(42)

    cfg = load_config(MODELS[args.experiment], profile=args.profile)
    data_root = Path(cfg["data_root"])
    artifacts = Path(cfg["artifacts_root"])
    crop = int(cfg.get("model", {}).get("crop_size", 384))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = artifacts / "checkpoints" / args.experiment / "best.pt"

    model = build_model(cfg)
    model = load_checkpoint(model, ckpt, device)
    has_seg = bool(getattr(model, "segmentation", False))

    # Load worst case from robustness results if present
    rob_path = Path(args.robustness_json)
    if not rob_path.is_absolute():
        rob_path = REPO_ROOT / rob_path
    worst_label = None
    worst_params: Dict[str, Any] = {}
    worst_meta: Dict[str, Any] = {}
    if rob_path.exists():
        all_r = json.loads(rob_path.read_text(encoding="utf-8"))
        res = all_r.get(args.experiment) or {}
        wc = res.get("worst_case") or {}
        worst_label = wc.get("label")
        if worst_label and worst_label in (res.get("perturbations") or {}):
            pm = res["perturbations"][worst_label]
            worst_params = pm.get("params") or {}
            fam = pm.get("family")
            worst_meta = {
                "label": worst_label,
                "auc": pm.get("auc"),
                "pixel_f1": pm.get("pixel_f1"),
                "gap": wc.get("gap_from_clean"),
                "clean_auc": res.get("clean", {}).get("auc"),
                "family": fam,
                "mechanism": mechanism_for(worst_label),
            }
            pert = (fam, worst_params)
        else:
            pert = None
    else:
        pert = None

    logger.info("Mining clean failures...")
    clean_cases = collect_cases(
        model, data_root, crop, device, has_seg, None, max_samples=args.max_samples
    )
    fn = [c for c in clean_cases if c["kind"] == "false_negative"]
    fp = [c for c in clean_cases if c["kind"] == "false_positive"]
    poor = [c for c in clean_cases if c["kind"] == "poor_localization"]
    # sort poor by f1
    poor = sorted(poor, key=lambda c: (c["f1"] if c["f1"] == c["f1"] else 1.0))

    fig_dir = artifacts / "figures" / "failures"
    paths = []
    save_grid(fn, fig_dir / "false_negatives_clean.png", "False negatives (clean)", n=6)
    paths.append("artifacts/figures/failures/false_negatives_clean.png")
    save_grid(fp, fig_dir / "false_positives_clean.png", "False positives (clean)", n=6)
    paths.append("artifacts/figures/failures/false_positives_clean.png")
    save_grid(poor, fig_dir / "poor_localization_clean.png", "Poor localization (clean)", n=6)
    paths.append("artifacts/figures/failures/poor_localization_clean.png")

    if pert is not None:
        logger.info("Mining worst-pert failures: %s", worst_label)
        pert_cases = collect_cases(
            model, data_root, crop, device, has_seg, pert, max_samples=args.max_samples
        )
        fn_p = [c for c in pert_cases if c["kind"] == "false_negative"]
        save_grid(
            fn_p,
            fig_dir / "false_negatives_worst_pert.png",
            f"False negatives under {worst_label}",
            n=6,
        )
        paths.append("artifacts/figures/failures/false_negatives_worst_pert.png")

    from collections import Counter

    stats = {
        "experiment": args.experiment,
        "checkpoint": str(ckpt),
        "n_cases": len(clean_cases),
        "kind_counts": dict(Counter(c["kind"] for c in clean_cases)),
    }
    write_failure_md(stats, worst_meta, REPO_ROOT / "FAILURE_ANALYSIS.md", paths)
    (artifacts / "logs" / "failure_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
