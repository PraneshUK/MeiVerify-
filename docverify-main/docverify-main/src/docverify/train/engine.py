"""Train/val loops with AMP, EMA, cosine schedule, early stopping."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from torch.amp import GradScaler, autocast
except ImportError:  # pragma: no cover
    from torch.cuda.amp import GradScaler, autocast  # type: ignore

from docverify.eval.metrics import image_auc_ap, pixel_metrics
from docverify.train.losses import DetectorLoss
from docverify.utils.logging import get_logger

logger = get_logger(__name__)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.copy_(v * d + msd[k] * (1.0 - d))
            else:
                v.copy_(msd[k])


def _set_backbone_lr(optimizer_param_groups_done: bool = False) -> None:
    pass


def build_optimizer(
    model: nn.Module,
    lr_head: float,
    lr_backbone: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("encoder", "backbone", "noise.bayar")):
            backbone_params.append(p)
        else:
            head_params.append(p)
    if not backbone_params:
        backbone_params = []
        head_params = [p for p in model.parameters() if p.requires_grad]
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay})
    if head_params:
        groups.append({"params": head_params, "lr": lr_head, "weight_decay": weight_decay})
    return torch.optim.AdamW(groups, lr=lr_head, weight_decay=weight_decay)


def cosine_lr(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    epochs: int,
    warmup_epochs: int,
    base_lrs: List[float],
) -> None:
    if epoch < warmup_epochs:
        scale = float(epoch + 1) / max(1, warmup_epochs)
    else:
        t = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        scale = 0.5 * (1.0 + math.cos(math.pi * t))
    for g, base in zip(optimizer.param_groups, base_lrs):
        g["lr"] = base * scale


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    has_seg: bool,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    scores: List[float] = []
    labels: List[int] = []
    probs_pix: List[np.ndarray] = []
    masks_pix: List[np.ndarray] = []

    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        images = batch["image"].to(device)
        y = batch["label"]
        if torch.is_tensor(y):
            y_np = y.cpu().numpy().astype(np.int32)
        else:
            y_np = np.asarray(y, dtype=np.int32)
        if device.type == "cuda":
            with autocast(device_type="cuda", enabled=True):
                out = model(images)
        else:
            out = model(images)
        logit = out["cls_logit"].float().cpu().numpy()
        prob = 1.0 / (1.0 + np.exp(-logit))
        # For seg models, also use top-k mean of mask probs as a secondary score
        # and take the max — helps when the crop only partially covers the region.
        if has_seg and out.get("seg_logit") is not None:
            seg_prob = torch.sigmoid(out["seg_logit"].float())
            b, _, h, w = seg_prob.shape
            flat = seg_prob.view(b, -1)
            k = max(1, int(0.05 * h * w))
            topk_mean = flat.topk(k, dim=1).values.mean(dim=1).cpu().numpy()
            prob = np.maximum(prob, topk_mean)
        scores.extend(prob.tolist())
        labels.extend(y_np.tolist())

        if has_seg and out.get("seg_logit") is not None and "mask" in batch:
            seg = torch.sigmoid(out["seg_logit"].float()).cpu().numpy()
            masks = batch["mask"]
            if torch.is_tensor(masks):
                masks = masks.numpy()
            for i in range(seg.shape[0]):
                probs_pix.append(seg[i, 0])
                masks_pix.append(masks[i].astype(np.float32))

    metrics = image_auc_ap(np.asarray(scores), np.asarray(labels))
    metrics["n"] = float(len(labels))
    if probs_pix:
        from docverify.eval.metrics import binary_f1, binary_iou

        # Adaptive threshold: max F1 on images with GT positives
        pos_pairs = [(p, m) for p, m in zip(probs_pix, masks_pix) if float(m.max()) > 0.5]
        best_thr, best_f1 = 0.5, -1.0
        for thr in (0.2, 0.3, 0.4, 0.5, 0.6):
            vals = [binary_f1(p, m, thr=thr) for p, m in pos_pairs] if pos_pairs else [0.0]
            mean_f1 = float(np.mean(vals))
            if mean_f1 > best_f1:
                best_f1 = mean_f1
                best_thr = thr
        ious, f1s = [], []
        for p, m in pos_pairs:
            ious.append(binary_iou(p, m, thr=best_thr))
            f1s.append(binary_f1(p, m, thr=best_thr))
        metrics["pixel_iou"] = float(np.mean(ious)) if ious else 0.0
        metrics["pixel_f1"] = float(np.mean(f1s)) if f1s else 0.0
        metrics["pixel_thr"] = float(best_thr)
        metrics["seg_prob_mean"] = float(np.mean([float(p.mean()) for p in probs_pix]))
        metrics["seg_prob_p99"] = float(np.mean([float(np.quantile(p, 0.99)) for p in probs_pix]))
    else:
        metrics["pixel_iou"] = float("nan")
        metrics["pixel_f1"] = float("nan")
    return metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: DetectorLoss,
    device: torch.device,
    scaler: Optional[GradScaler],
    grad_accum: int = 1,
    ema: Optional[ModelEMA] = None,
    has_seg: bool = True,
) -> Dict[str, float]:
    model.train()
    total = 0.0
    n = 0
    sums = {"loss_cls": 0.0, "loss_seg": 0.0, "loss_bce": 0.0, "loss_dice": 0.0}
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True).float()
        masks = batch.get("mask")
        if masks is not None:
            masks = masks.to(device, non_blocking=True)

        use_amp = device.type == "cuda" and scaler is not None
        if use_amp:
            with autocast(device_type="cuda", enabled=True):
                out = model(images)
                if not has_seg:
                    out["seg_logit"] = None
                losses = loss_fn(out, masks if has_seg else None, labels)
                loss = losses["loss"] / grad_accum
        else:
            out = model(images)
            if not has_seg:
                out["seg_logit"] = None
            losses = loss_fn(out, masks if has_seg else None, labels)
            loss = losses["loss"] / grad_accum

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum == 0:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        bs = images.size(0)
        total += float(losses["loss"].item()) * bs
        n += bs
        for k in sums:
            sums[k] += float(losses[k].item()) * bs

    out_m = {"loss": total / max(n, 1)}
    for k, v in sums.items():
        out_m[k] = v / max(n, 1)
    return out_m


@dataclass
class TrainResult:
    best_metrics: Dict[str, float] = field(default_factory=dict)
    history: List[Dict[str, float]] = field(default_factory=list)
    train_seconds: float = 0.0
    best_path: str = ""
