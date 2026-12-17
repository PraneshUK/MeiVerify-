"""Config-driven robustness harness — test-set only, inference-time.

Produces:
  - matrix: perturbation × severity → AUC, pixel-F1, IoU
  - clean baseline metrics
  - worst-case row (min AUC across perturbations)
  - optional FGSM/PGD if enabled and model is differentiable
  - JSON + markdown tables under artifacts/logs/robustness/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from docverify.data.datasets import TamperDataset
from docverify.data.transforms import build_eval_transform
from docverify.eval.metrics import binary_f1, binary_iou, image_auc_ap
from docverify.eval.perturbations import apply_perturbation, severity_label
from docverify.models.detector import build_model
from docverify.utils.config import REPO_ROOT, load_config, load_dotenv_if_present
from docverify.utils.logging import get_logger
from docverify.utils.seed import seed_everything

logger = get_logger(__name__)

MODELS = {
    "baseline_scratch_cnn": "configs/detector/baseline_scratch_cnn.yaml",
    "baseline_pretrained_cnn": "configs/detector/baseline_pretrained_cnn.yaml",
    "rgb_only_vit": "configs/detector/rgb_only_vit.yaml",
    "dual_stream": "configs/detector/dual_stream.yaml",
}


def _collate(batch):
    labels = torch.stack([b["label"] for b in batch]).float()
    masks = torch.stack([b["mask"] for b in batch]).float()
    return {
        "raw_rgb": [b["raw_rgb"] for b in batch],
        "label": labels,
        "mask": masks,
        "sample_id": [b["sample_id"] for b in batch],
    }


def _rgb_list_to_tensor(rgb_list: List[np.ndarray]) -> torch.Tensor:
    return torch.stack(
        [torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in rgb_list],
        dim=0,
    )


class RobustnessDataset(TamperDataset):
    """Eval crops as uint8 RGB + mask + label (tensorize after optional perturbation)."""

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_path = self.data_root / rec["image_path"]
        mask_path = self.data_root / rec["mask_path"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(img_path)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask = (mask > 127).astype(np.uint8)
        label = int(rec["label"])

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        if not isinstance(image, np.ndarray):
            raise TypeError("RobustnessDataset expects numpy crops before tensorization")
        if mask.dtype != np.uint8:
            mask = (np.asarray(mask) > 0.5).astype(np.uint8)

        return {
            "raw_rgb": np.ascontiguousarray(image.astype(np.uint8)),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "label": torch.tensor(label, dtype=torch.float32),
            "sample_id": rec["sample_id"],
            "source_doc_id": rec["source_doc_id"],
            "manip_type": rec.get("manip_type", "unknown"),
        }


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(sd, strict=False)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
    has_seg: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    images = images.to(device)
    if device.type == "cuda":
        from torch.amp import autocast

        with autocast(device_type="cuda", enabled=True):
            out = model(images)
    else:
        out = model(images)
    logit = out["cls_logit"].float().cpu().numpy()
    prob = 1.0 / (1.0 + np.exp(-logit))
    seg = None
    if has_seg and out.get("seg_logit") is not None:
        seg_prob = torch.sigmoid(out["seg_logit"].float())
        b, _, h, w = seg_prob.shape
        flat = seg_prob.view(b, -1)
        k = max(1, int(0.05 * h * w))
        topk = flat.topk(k, dim=1).values.mean(dim=1).cpu().numpy()
        prob = np.maximum(prob, topk)
        seg = seg_prob.cpu().numpy()[:, 0]
    return prob, seg


def evaluate_arrays(
    scores: np.ndarray,
    labels: np.ndarray,
    seg_probs: Optional[List[np.ndarray]],
    masks: Optional[List[np.ndarray]],
    pixel_thr: float = 0.5,
) -> Dict[str, float]:
    m = image_auc_ap(scores, labels)
    if seg_probs and masks:
        ious, f1s = [], []
        for p, gt in zip(seg_probs, masks):
            if float(np.max(gt)) < 0.5 and float(np.max(p)) < 0.5:
                continue
            if float(np.max(gt)) < 0.5:
                continue  # only score GT-positive for localization
            ious.append(binary_iou(p, gt, thr=pixel_thr))
            f1s.append(binary_f1(p, gt, thr=pixel_thr))
        m["pixel_iou"] = float(np.mean(ious)) if ious else float("nan")
        m["pixel_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    else:
        m["pixel_iou"] = float("nan")
        m["pixel_f1"] = float("nan")
    m["n"] = float(len(labels))
    return m


def run_clean_and_perturbed(
    model: torch.nn.Module,
    data_root: Path,
    crop: int,
    device: torch.device,
    has_seg: bool,
    pert_name: Optional[str],
    pert_params: Optional[Dict[str, Any]],
    seed: int,
    batch_size: int = 4,
    max_samples: Optional[int] = None,
    pixel_thr: float = 0.5,
) -> Dict[str, float]:
    """Evaluate on test split, optionally applying a perturbation to the crop."""
    tf = build_eval_transform(crop)
    ds = RobustnessDataset(
        data_root, "test", transform=tf, as_tensor=False, relabel_empty_crops=False
    )
    # force our __getitem__ path (parent as_tensor unused)
    if max_samples is not None:
        ds.records = ds.records[:max_samples]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate, num_workers=0)

    scores: List[float] = []
    labels: List[int] = []
    segs: List[np.ndarray] = []
    masks: List[np.ndarray] = []

    for batch in loader:
        rgb_list = batch["raw_rgb"]
        if pert_name is not None:
            rgb_list = [
                apply_perturbation(raw, pert_name, pert_params or {}, seed=seed + i)
                for i, raw in enumerate(rgb_list)
            ]
        imgs = _rgb_list_to_tensor(rgb_list)

        prob, seg = predict_batch(model, imgs, device, has_seg=has_seg)
        y = batch["label"].cpu().numpy().astype(np.int32)
        scores.extend(prob.tolist())
        labels.extend(y.tolist())
        if seg is not None:
            msk = batch["mask"].cpu().numpy()
            for j in range(seg.shape[0]):
                segs.append(seg[j])
                masks.append(msk[j])

    return evaluate_arrays(
        np.asarray(scores),
        np.asarray(labels),
        segs if segs else None,
        masks if masks else None,
        pixel_thr=pixel_thr,
    )


def fgsm_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    device: torch.device,
) -> torch.Tensor:
    """FGSM on image-level score; eps in pixel units /255."""
    model.eval()
    x = images.clone().detach().to(device).requires_grad_(True)
    y = labels.to(device)
    out = model(x)
    logit = out["cls_logit"]
    # maximize loss for true class (push toward wrong)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
    model.zero_grad()
    loss.backward()
    grad = x.grad.detach().sign()
    adv = torch.clamp(x + (eps / 255.0) * grad, 0.0, 1.0)
    return adv.detach()


def run_adversarial(
    model: torch.nn.Module,
    data_root: Path,
    crop: int,
    device: torch.device,
    has_seg: bool,
    method: str,
    params: Dict[str, Any],
    batch_size: int = 2,
    max_samples: Optional[int] = None,
) -> Dict[str, float]:
    tf = build_eval_transform(crop)
    ds = RobustnessDataset(
        data_root, "test", transform=tf, as_tensor=True, relabel_empty_crops=False
    )
    if max_samples is not None:
        ds.records = ds.records[:max_samples]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate, num_workers=0)

    scores: List[float] = []
    labels: List[int] = []
    eps = float(params.get("eps", 2))
    steps = int(params.get("steps", 10))
    step_size = float(params.get("step_size", 0.5))

    for batch in loader:
        imgs = _rgb_list_to_tensor(batch["raw_rgb"]).to(device)
        y = batch["label"].to(device)
        if method == "fgsm":
            adv = fgsm_attack(model, imgs, y, eps=eps, device=device)
        elif method == "pgd":
            adv = imgs.clone().detach()
            for _ in range(steps):
                adv = fgsm_attack(model, adv, y, eps=step_size, device=device)
                delta = torch.clamp(adv - imgs, -eps / 255.0, eps / 255.0)
                adv = torch.clamp(imgs + delta, 0.0, 1.0)
        else:
            raise ValueError(method)

        with torch.no_grad():
            prob, _ = predict_batch(model, adv, device, has_seg=has_seg)
        scores.extend(prob.tolist())
        labels.extend(y.cpu().numpy().astype(np.int32).tolist())

    return evaluate_arrays(np.asarray(scores), np.asarray(labels), None, None)


def load_robustness_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def expand_perturbations(cfg: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Return list of (family, label, params). Skips adversarial families here."""
    out: List[Tuple[str, str, Dict[str, Any]]] = []
    skip = {"fgsm", "pgd"}
    for name, body in (cfg.get("perturbations") or {}).items():
        if name in skip:
            continue
        if isinstance(body, dict) and body.get("enabled") is False:
            continue
        sevs = body.get("severities") if isinstance(body, dict) else body
        for sev in sevs or [{}]:
            params = dict(sev)
            label = severity_label(name, params)
            out.append((name, label, params))
    return out


def run_model_harness(
    experiment: str,
    detector_cfg_path: str,
    profile: str,
    rob_cfg: Dict[str, Any],
    max_samples: Optional[int] = None,
    skip_adv: bool = False,
) -> Dict[str, Any]:
    cfg = load_config(detector_cfg_path, profile=profile)
    seed = int(rob_cfg.get("seed", cfg.get("seed", 42)))
    seed_everything(seed)
    data_root = Path(cfg["data_root"])
    artifacts = Path(cfg["artifacts_root"])
    crop = int(cfg.get("model", {}).get("crop_size", 384))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = artifacts / "checkpoints" / experiment / "best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

    # Avoid re-downloading pretrained weights for eval when possible
    if "model" in cfg and cfg["model"].get("type") in {"scratch_cnn", "pretrained_cnn", "rgb_only", "dual_stream"}:
        # build with pretrained=True is fine if weights cached
        pass
    model = build_model(cfg)
    model = load_checkpoint(model, ckpt, device)
    has_seg = bool(getattr(model, "segmentation", False))

    # Pixel thr from val would be ideal; use 0.5 default, 0.6 if dual/rgb
    pixel_thr = 0.6 if has_seg else 0.5

    logger.info("[%s] clean evaluation...", experiment)
    clean = run_clean_and_perturbed(
        model, data_root, crop, device, has_seg, None, None, seed,
        max_samples=max_samples, pixel_thr=pixel_thr,
    )
    results: Dict[str, Any] = {
        "experiment": experiment,
        "checkpoint": str(ckpt),
        "clean": clean,
        "perturbations": {},
        "adversarial": {},
    }

    for family, label, params in expand_perturbations(rob_cfg):
        logger.info("[%s] %s", experiment, label)
        m = run_clean_and_perturbed(
            model, data_root, crop, device, has_seg, family, params, seed,
            max_samples=max_samples, pixel_thr=pixel_thr,
        )
        m["family"] = family
        m["params"] = params
        m["delta_auc"] = float(m.get("auc", float("nan")) - clean.get("auc", float("nan")))
        results["perturbations"][label] = m

    if not skip_adv:
        for adv_name in ("fgsm", "pgd"):
            body = (rob_cfg.get("perturbations") or {}).get(adv_name) or {}
            if not body.get("enabled", False):
                continue
            for sev in body.get("severities") or []:
                label = severity_label(adv_name, sev)
                logger.info("[%s] adversarial %s", experiment, label)
                try:
                    m = run_adversarial(
                        model, data_root, crop, device, has_seg, adv_name, sev,
                        max_samples=max_samples,
                    )
                    m["family"] = adv_name
                    m["params"] = dict(sev)
                    m["delta_auc"] = float(m.get("auc", float("nan")) - clean.get("auc", float("nan")))
                    results["adversarial"][label] = m
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Adversarial %s failed: %s", label, exc)
                    results["adversarial"][label] = {"error": str(exc)}

    # Worst-case among non-adversarial
    aucs = {
        k: v.get("auc")
        for k, v in results["perturbations"].items()
        if isinstance(v.get("auc"), (int, float)) and v["auc"] == v["auc"]
    }
    if aucs:
        worst_k = min(aucs, key=aucs.get)
        results["worst_case"] = {
            "label": worst_k,
            "auc": aucs[worst_k],
            "gap_from_clean": float(clean.get("auc", float("nan")) - aucs[worst_k]),
            "metrics": results["perturbations"][worst_k],
        }
    else:
        results["worst_case"] = None

    results["clean_auc"] = clean.get("auc")
    results["worst_auc"] = results["worst_case"]["auc"] if results["worst_case"] else None
    results["robustness_gap"] = (
        results["worst_case"]["gap_from_clean"] if results["worst_case"] else None
    )
    return results


def write_markdown_table(all_results: Dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Robustness matrix",
        "",
        "Test-set only. Clean metrics and per-perturbation degradation.",
        "",
    ]
    for exp, res in all_results.items():
        lines.append(f"## {exp}")
        lines.append("")
        clean = res.get("clean", {})
        lines.append(
            f"- **Clean AUC**: {clean.get('auc')}  |  **AP**: {clean.get('ap')}  |  "
            f"**pixel F1**: {clean.get('pixel_f1')}  |  **IoU**: {clean.get('pixel_iou')}"
        )
        wc = res.get("worst_case")
        if wc:
            lines.append(
                f"- **Worst-case**: `{wc['label']}` → AUC **{wc['auc']:.4f}** "
                f"(gap **{wc['gap_from_clean']:.4f}**)"
            )
        lines.append("")
        lines.append("| Perturbation | AUC | AP | Pixel F1 | IoU | ΔAUC |")
        lines.append("|--------------|----:|---:|---------:|----:|-----:|")
        lines.append(
            f"| clean | {clean.get('auc')} | {clean.get('ap')} | {clean.get('pixel_f1')} | "
            f"{clean.get('pixel_iou')} | 0 |"
        )
        for label, m in (res.get("perturbations") or {}).items():
            lines.append(
                f"| {label} | {m.get('auc')} | {m.get('ap')} | {m.get('pixel_f1')} | "
                f"{m.get('pixel_iou')} | {m.get('delta_auc')} |"
            )
        if res.get("adversarial"):
            lines.append("")
            lines.append("### Adversarial")
            lines.append("| Attack | AUC | AP | ΔAUC |")
            lines.append("|--------|----:|---:|-----:|")
            for label, m in res["adversarial"].items():
                if "error" in m:
                    lines.append(f"| {label} | err | — | — |")
                else:
                    lines.append(
                        f"| {label} | {m.get('auc')} | {m.get('ap')} | {m.get('delta_auc')} |"
                    )
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="DocVerify robustness harness")
    parser.add_argument(
        "--config",
        default="configs/robustness/perturbations.yaml",
        help="Perturbation config",
    )
    parser.add_argument("--profile", default=os.environ.get("DOCVERIFY_PROFILE", "t4"))
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Subset of model experiment names",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Cap test samples (debug)")
    parser.add_argument("--skip-adv", action="store_true")
    parser.add_argument("--quick", action="store_true", help="max-samples=80, skip adv")
    args = parser.parse_args()

    load_dotenv_if_present()
    if args.quick:
        args.max_samples = args.max_samples or 80
        args.skip_adv = True

    rob_path = Path(args.config)
    if not rob_path.is_absolute():
        rob_path = REPO_ROOT / rob_path
    rob_cfg = load_robustness_config(rob_path)

    model_names = args.models or list(MODELS.keys())
    all_results: Dict[str, Any] = {}
    out_dir = REPO_ROOT / "artifacts" / "logs" / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in model_names:
        if name not in MODELS:
            logger.warning("Unknown model %s, skip", name)
            continue
        try:
            res = run_model_harness(
                name,
                MODELS[name],
                args.profile,
                rob_cfg,
                max_samples=args.max_samples,
                skip_adv=args.skip_adv,
            )
            all_results[name] = res
            (out_dir / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.error("Harness failed for %s: %s", name, exc)
            all_results[name] = {"error": str(exc)}

    (out_dir / "all_models.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    write_markdown_table(all_results, out_dir / "robustness_matrix.md")
    logger.info("Wrote robustness results under %s", out_dir)
    print(f"Robustness results → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
