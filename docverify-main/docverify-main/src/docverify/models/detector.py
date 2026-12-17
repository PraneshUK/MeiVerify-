"""Dual-stream tamper detector: RGB + noise → fusion → seg + cls heads."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from docverify.models.backbones import TimmEncoder
from docverify.models.decoder import FPNDecoder, SEBlock, ConvBNReLU
from docverify.models.noise_stream import NoiseStream
from docverify.models.baselines import build_baseline, RGBOnlyDetector, ResNetClassifier


class DualStreamDetector(nn.Module):
    def __init__(
        self,
        backbone: str = "swin_tiny_patch4_window7_224",
        img_size: int = 384,
        pretrained: bool = True,
        topk: float = 0.05,
        noise_out: int = 64,
        use_se: bool = True,
        ela_channel: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = TimmEncoder(backbone, pretrained=pretrained, img_size=img_size)
        self.noise = NoiseStream(out_channels=noise_out)
        self.topk = topk
        self.ela_channel = ela_channel
        chs = list(self.encoder.feature_channels)
        # Fuse noise features into deepest + mid scales via projection
        self.noise_projs = nn.ModuleList()
        self.fuse = nn.ModuleList()
        for c in chs:
            self.noise_projs.append(nn.Conv2d(noise_out, c, 1))
            self.fuse.append(
                nn.Sequential(
                    ConvBNReLU(c * 2, c),
                    SEBlock(c) if use_se else nn.Identity(),
                )
            )
        self.decoder = FPNDecoder(chs, fpn_dim=128, use_se=use_se)
        feat_dim = chs[-1]
        self.cls_mlp = nn.Sequential(
            nn.Linear(feat_dim + 1, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.segmentation = True

    def _topk_pool(self, seg_logit: torch.Tensor) -> torch.Tensor:
        b, _, h, w = seg_logit.shape
        flat = seg_logit.view(b, -1)
        k = max(1, int(self.topk * h * w))
        vals, _ = torch.topk(flat, k=k, dim=1)
        return vals.mean(dim=1, keepdim=True)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        rgb_feats = self.encoder(x)
        nfeat = self.noise(x)
        fused: List[torch.Tensor] = []
        for i, rf in enumerate(rgb_feats):
            nf = F.interpolate(nfeat, size=rf.shape[-2:], mode="bilinear", align_corners=False)
            nf = self.noise_projs[i](nf)
            cat = torch.cat([rf, nf], dim=1)
            fused.append(self.fuse[i](cat))
        seg = self.decoder(fused, out_size=x.shape[-2:])
        pooled = self.pool(fused[-1]).flatten(1)
        topk = self._topk_pool(seg)
        cls = self.cls_mlp(torch.cat([pooled, topk], dim=1)).view(-1)
        return {"cls_logit": cls, "seg_logit": seg}

    def register_bayar_hook(self, optimizer: torch.optim.Optimizer) -> None:
        self.noise.register_bayar_hook(optimizer)


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    mtype = cfg.get("model", {}).get("type", "dual_stream")
    if mtype in {"scratch_cnn", "pretrained_cnn", "rgb_only"}:
        return build_baseline(cfg)
    backbone = cfg.get("model", {}).get("backbone", "swin_tiny_patch4_window7_224")
    img_size = int(cfg.get("model", {}).get("crop_size", 384))
    topk = float(cfg.get("model", {}).get("topk", 0.05))
    use_se = bool(cfg.get("model", {}).get("se_fusion", True))
    ela = bool(cfg.get("model", {}).get("ela_channel", False))
    return DualStreamDetector(
        backbone=backbone,
        img_size=img_size,
        pretrained=True,
        topk=topk,
        use_se=use_se,
        ela_channel=ela,
    )


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
