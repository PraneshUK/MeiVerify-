"""BCE + Dice + Focal combined objective."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-image soft Dice; average only over images with positive GT.

    All-negative images would otherwise reward predicting zeros everywhere and
    drown the rare positive pixels.
    """
    probs = torch.sigmoid(logits)
    targets = targets.float()
    dims = tuple(range(1, probs.ndim))
    inter = (probs * targets).sum(dims)
    union = probs.sum(dims) + targets.sum(dims)
    dice = (2 * inter + eps) / (union + eps)
    has_pos = targets.flatten(1).sum(dim=1) > 0.5
    if has_pos.any():
        return 1.0 - dice[has_pos].mean()
    # No positives in batch: light penalty on false-positive mass
    return probs.mean() * 0.1


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: Optional[float] = 0.25,
) -> torch.Tensor:
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(targets >= 0.5, p, 1 - p)
    loss = (1 - pt) ** gamma * bce
    if alpha is not None:
        w = torch.where(targets >= 0.5, alpha, 1 - alpha)
        loss = w * loss
    return loss.mean()


class DetectorLoss(nn.Module):
    def __init__(
        self,
        lambda_seg: float = 1.0,
        lambda_cls: float = 0.5,
        focal_gamma: float = 2.0,
        bce_pos_weight: Optional[float] = None,
        use_dice: bool = True,
    ) -> None:
        super().__init__()
        self.lambda_seg = lambda_seg
        self.lambda_cls = lambda_cls
        self.focal_gamma = focal_gamma
        self.bce_pos_weight = bce_pos_weight
        self.use_dice = use_dice

    def forward(
        self,
        outputs: Dict[str, Optional[torch.Tensor]],
        masks: Optional[torch.Tensor],
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        cls_logit = outputs["cls_logit"]
        seg_logit = outputs.get("seg_logit")

        loss_cls = focal_loss(cls_logit, labels, gamma=self.focal_gamma)
        loss_seg = torch.tensor(0.0, device=cls_logit.device)
        loss_bce = torch.tensor(0.0, device=cls_logit.device)
        loss_dice = torch.tensor(0.0, device=cls_logit.device)

        if seg_logit is not None and masks is not None:
            if masks.ndim == 3:
                masks_t = masks.unsqueeze(1).float()
            else:
                masks_t = masks.float()
            # resize mask if needed
            if masks_t.shape[-2:] != seg_logit.shape[-2:]:
                masks_t = F.interpolate(masks_t, size=seg_logit.shape[-2:], mode="nearest")

            if self.bce_pos_weight is not None:
                pos_weight = torch.tensor([self.bce_pos_weight], device=seg_logit.device)
            else:
                # auto from batch; floor at 10 so tiny regions still matter
                pos = masks_t.sum()
                neg = masks_t.numel() - pos
                pw = (neg / pos.clamp(min=1.0)).clamp(10.0, 100.0)
                pos_weight = pw.detach()

            # Per-pixel weighted BCE (pos_weight applies to positive class)
            loss_bce = F.binary_cross_entropy_with_logits(
                seg_logit, masks_t, pos_weight=pos_weight
            )
            if self.use_dice:
                loss_dice = dice_loss(seg_logit, masks_t)
            # Dice up-weighted: scale-invariant to tiny regions
            loss_seg = loss_bce + 2.0 * loss_dice

        total = self.lambda_cls * loss_cls + self.lambda_seg * loss_seg
        return {
            "loss": total,
            "loss_cls": loss_cls.detach(),
            "loss_seg": loss_seg.detach(),
            "loss_bce": loss_bce.detach(),
            "loss_dice": loss_dice.detach(),
        }
