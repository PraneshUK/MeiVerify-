"""Classification baselines: scratch CNN, pretrained CNN, RGB-only encoder+decoder."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from docverify.models.backbones import TimmEncoder
from docverify.models.decoder import FPNDecoder


class ResNetClassifier(nn.Module):
    """Image-level only. Scratch or pretrained ResNet-50."""

    def __init__(self, pretrained: bool = False, name: str = "resnet50") -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=1)
        self.segmentation = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logit = self.backbone(x).view(-1)
        return {"cls_logit": logit, "seg_logit": None}


class RGBOnlyDetector(nn.Module):
    """RGB stream + FPN decoder + classification head (no noise stream)."""

    def __init__(
        self,
        backbone: str = "swin_tiny_patch4_window7_224",
        img_size: int = 384,
        pretrained: bool = True,
        topk: float = 0.05,
    ) -> None:
        super().__init__()
        self.encoder = TimmEncoder(backbone, pretrained=pretrained, img_size=img_size)
        chs = self.encoder.feature_channels
        self.decoder = FPNDecoder(chs, fpn_dim=128, use_se=True)
        self.topk = topk
        feat_dim = chs[-1]
        self.cls_mlp = nn.Sequential(
            nn.Linear(feat_dim + 1, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )
        self.segmentation = True
        self.pool = nn.AdaptiveAvgPool2d(1)

    def _topk_pool(self, seg_logit: torch.Tensor) -> torch.Tensor:
        b, _, h, w = seg_logit.shape
        flat = seg_logit.view(b, -1)
        k = max(1, int(self.topk * h * w))
        vals, _ = torch.topk(flat, k=k, dim=1)
        return vals.mean(dim=1, keepdim=True)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encoder(x)
        seg = self.decoder(feats, out_size=x.shape[-2:])
        pooled = self.pool(feats[-1]).flatten(1)
        topk = self._topk_pool(seg)
        cls = self.cls_mlp(torch.cat([pooled, topk], dim=1)).view(-1)
        return {"cls_logit": cls, "seg_logit": seg}


def build_baseline(cfg: Dict[str, Any]) -> nn.Module:
    mtype = cfg.get("model", {}).get("type", "pretrained_cnn")
    backbone = cfg.get("model", {}).get("backbone", "swin_tiny_patch4_window7_224")
    img_size = int(cfg.get("model", {}).get("crop_size", cfg.get("model", {}).get("image_size", 384)))
    if mtype == "scratch_cnn":
        return ResNetClassifier(pretrained=False, name="resnet50")
    if mtype == "pretrained_cnn":
        return ResNetClassifier(pretrained=True, name="resnet50")
    if mtype == "rgb_only":
        return RGBOnlyDetector(backbone=backbone, img_size=img_size, pretrained=True)
    raise ValueError(f"Unknown baseline type: {mtype}")
