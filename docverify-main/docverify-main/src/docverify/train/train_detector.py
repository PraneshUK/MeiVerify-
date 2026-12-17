"""CLI: train one detector config and write metrics to artifacts."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader

try:
    from torch.amp import GradScaler
except ImportError:  # pragma: no cover
    from torch.cuda.amp import GradScaler  # type: ignore

from docverify.data.datasets import TamperDataset
from docverify.models.detector import build_model, count_parameters
from docverify.train.engine import (
    ModelEMA,
    build_optimizer,
    cosine_lr,
    evaluate,
    train_one_epoch,
)
from docverify.train.losses import DetectorLoss
from docverify.utils.config import load_config, load_dotenv_if_present
from docverify.utils.logging import get_logger
from docverify.utils.seed import seed_everything, worker_init_fn
from docverify.utils.tracking import create_tracker

logger = get_logger(__name__)


def _collate(batch):
    import torch

    images = torch.stack([b["image"] for b in batch], dim=0)
    labels = torch.stack([b["label"] if torch.is_tensor(b["label"]) else torch.tensor(b["label"]) for b in batch])
    masks = torch.stack([b["mask"] if torch.is_tensor(b["mask"]) else torch.tensor(b["mask"]) for b in batch])
    return {
        "image": images,
        "label": labels.float(),
        "mask": masks.float(),
        "sample_id": [b["sample_id"] for b in batch],
    }


def _maybe_transform(crop_size: int, train: bool):
    try:
        from docverify.data.transforms import build_eval_transform, build_train_transform

        return build_train_transform(crop_size) if train else build_eval_transform(crop_size)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Albumentations unavailable (%s); using center/random numpy crop.", exc)
        import numpy as np

        def _crop(image, mask, size=crop_size, random_crop=train):
            h, w = image.shape[:2]
            if h < size or w < size:
                pad_h = max(0, size - h)
                pad_w = max(0, size - w)
                image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant")
                h, w = image.shape[:2]
            if random_crop:
                y0 = np.random.randint(0, h - size + 1)
                x0 = np.random.randint(0, w - size + 1)
            else:
                y0 = (h - size) // 2
                x0 = (w - size) // 2
            return {
                "image": image[y0 : y0 + size, x0 : x0 + size],
                "mask": mask[y0 : y0 + size, x0 : x0 + size],
            }

        return lambda image, mask: _crop(image, mask)


def train_from_config(
    config_path: str,
    profile: Optional[str] = None,
    epochs_override: Optional[int] = None,
    quick: bool = False,
) -> Dict[str, Any]:
    load_dotenv_if_present()
    cfg = load_config(config_path, profile=profile)
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    exp = cfg.get("experiment", Path(config_path).stem)
    data_root = Path(cfg["data_root"])
    artifacts = Path(cfg["artifacts_root"])
    crop = int(cfg.get("model", {}).get("crop_size", 384))
    train_cfg = cfg.get("train", {})
    epochs = int(epochs_override or train_cfg.get("epochs", 20))
    if quick:
        epochs = min(epochs, 2)

    batch_size = int(train_cfg.get("batch_size", 2))
    accum = int(train_cfg.get("grad_accum_steps", 1))
    num_workers = int(train_cfg.get("num_workers", 0))
    # Windows spawn cannot pickle local lambdas; keep loaders in-process.
    if os.name == "nt":
        num_workers = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Experiment=%s device=%s crop=%d epochs=%d", exp, device, crop, epochs)

    train_tf = _maybe_transform(crop, train=True)
    val_tf = _maybe_transform(crop, train=False)

    train_ds = TamperDataset(
        data_root, "train", transform=train_tf, as_tensor=True, relabel_empty_crops=True
    )
    val_ds = TamperDataset(
        data_root, "val", transform=val_tf, as_tensor=True, relabel_empty_crops=False
    )
    test_ds = TamperDataset(
        data_root, "test", transform=val_tf, as_tensor=True, relabel_empty_crops=False
    )

    if quick:
        # Subset for smoke
        train_ds.records = train_ds.records[:64]
        val_ds.records = val_ds.records[:32]
        test_ds.records = test_ds.records[:32]

    loader_common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=device.type == "cuda" and num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_common)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_common)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_common)

    model = build_model(cfg).to(device)
    params = count_parameters(model)
    logger.info("Params: %s", params)

    # Gradient checkpointing if available
    if train_cfg.get("grad_checkpointing") and hasattr(model, "encoder"):
        enc = getattr(model, "encoder", None)
        if enc is not None and hasattr(enc, "model") and hasattr(enc.model, "set_grad_checkpointing"):
            enc.model.set_grad_checkpointing(True)

    has_seg = bool(getattr(model, "segmentation", True))
    loss_cfg = train_cfg.get("loss", {})
    loss_fn = DetectorLoss(
        lambda_seg=float(loss_cfg.get("lambda_seg", 2.0 if has_seg else 0.0)),
        lambda_cls=float(loss_cfg.get("lambda_cls", 1.0 if not has_seg else 0.5)),
        focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        bce_pos_weight=None if loss_cfg.get("bce_pos_weight", "auto") == "auto" else float(loss_cfg.get("bce_pos_weight")),
        use_dice=bool(loss_cfg.get("dice", True)),
    )
    if not has_seg:
        loss_fn.lambda_seg = 0.0

    lr_head = float(train_cfg.get("lr_head", 1e-4))
    lr_backbone = float(train_cfg.get("lr_backbone", 1e-5))
    wd = float(train_cfg.get("weight_decay", 0.05))
    optimizer = build_optimizer(model, lr_head, lr_backbone, wd)
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    if hasattr(model, "register_bayar_hook"):
        model.register_bayar_hook(optimizer)

    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    try:
        scaler = GradScaler("cuda", enabled=use_amp)
    except TypeError:
        scaler = GradScaler(enabled=use_amp)
    # Lower default EMA decay: 0.999 barely moves in short runs and left
    # the eval model near init (pixel-F1 stuck at 0).
    ema_decay = train_cfg.get("ema_decay", 0.99)
    ema = ModelEMA(model, decay=float(ema_decay)) if ema_decay else None

    ckpt_dir = artifacts / "checkpoints" / exp
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tracker = create_tracker(
        exp,
        config=cfg,
        run_name=exp,
        artifacts_root=artifacts,
        force_local=not bool(os.environ.get("WANDB_API_KEY")),
    )

    patience = int(train_cfg.get("early_stop_patience", 5))
    # Prefer AUC for selection; pixel-F1 was stuck at 0 and aborted training early.
    # Combined score: AUC + 0.25 * pixel_f1 once localization starts learning.
    metric_name = "val_auc_combo"
    best_score = -1.0
    bad_epochs = 0
    best_path = ckpt_dir / "best.pt"
    history = []
    t0 = time.time()

    warmup = int(train_cfg.get("warmup_epochs", 2))
    logger.info("Early-stop metric: %s (has_seg=%s)", metric_name, has_seg)

    for epoch in range(epochs):
        cosine_lr(optimizer, epoch, epochs, warmup, base_lrs)
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            scaler if use_amp else None,
            grad_accum=accum,
            ema=ema,
            has_seg=has_seg,
        )
        # Evaluate the live weights (not only EMA) so early epochs reflect learning.
        # Checkpoint still stores EMA when available (usually better late-run).
        val = evaluate(model, val_loader, device, has_seg=has_seg)
        eval_model = ema.ema if ema is not None else model
        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in tr.items()},
            **{f"val_{k}": v for k, v in val.items()},
            "lr": optimizer.param_groups[-1]["lr"],
        }
        history.append(row)
        tracker.log(row, step=epoch)
        logger.info(
            "epoch %d/%d loss=%.4f loss_seg=%.4f val_auc=%.4f val_pixel_f1=%s seg_p99=%s",
            epoch + 1,
            epochs,
            tr["loss"],
            tr.get("loss_seg", 0.0),
            val.get("auc", float("nan")),
            val.get("pixel_f1"),
            val.get("seg_prob_p99"),
        )

        auc_raw = float(val.get("auc") or 0.0)
        if auc_raw != auc_raw:
            auc_raw = 0.0
        # Oriented AUC for ranking (handles polarity flip)
        auc_score = max(auc_raw, 1.0 - auc_raw)
        pf1 = val.get("pixel_f1", 0.0)
        if pf1 != pf1:
            pf1 = 0.0
        score = auc_score + 0.25 * float(pf1)

        if score > best_score:
            best_score = float(score)
            bad_epochs = 0
            # Save LIVE weights (val metrics are computed on `model`, not EMA).
            # EMA lag previously produced test pixel-F1=0 despite strong val F1.
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "epoch": epoch,
                    "val": val,
                    "params": params,
                    "best_score": best_score,
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info("Early stopping at epoch %d", epoch + 1)
                break

    train_seconds = time.time() - t0

    # Load best and test
    if best_path.exists():
        state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=False)
    test_metrics = evaluate(model, test_loader, device, has_seg=has_seg)
    # Normalize polarity: report oriented AUC so "higher = better for tamper"
    auc = test_metrics.get("auc")
    if auc is not None and auc == auc and auc < 0.5:
        test_metrics["auc_raw"] = auc
        test_metrics["auc"] = 1.0 - float(auc)
        test_metrics["score_polarity_flipped"] = True
        if test_metrics.get("ap") == test_metrics.get("ap"):
            # AP not symmetrically flippable; recompute from inverted is ideal —
            # leave AP as-is and note flip for AUC only.
            pass
    else:
        test_metrics["score_polarity_flipped"] = False

    result = {
        "experiment": exp,
        "params": params,
        "train_seconds": train_seconds,
        "epochs_ran": len(history),
        "best_val_score": best_score,
        "test": test_metrics,
        "history_tail": history[-3:] if history else [],
        "checkpoint": str(best_path),
        "seed": seed,
        "profile": cfg.get("profile"),
    }
    out_json = artifacts / "logs" / exp / "result.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tracker.log_summary(result)
    tracker.finish()
    logger.info("Done %s test=%s time=%.1fs", exp, test_metrics, train_seconds)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="configs/detector/*.yaml")
    parser.add_argument("--profile", default=os.environ.get("DOCVERIFY_PROFILE", "t4"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="2 epochs, tiny subset smoke")
    args = parser.parse_args()
    train_from_config(args.config, profile=args.profile, epochs_override=args.epochs, quick=args.quick)


if __name__ == "__main__":
    main()
