"""FPN-style segmentation decoder."""

from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class FPNDecoder(nn.Module):
    """Lateral 1×1 + top-down upsample fuse → 1-channel logits at input res."""

    def __init__(
        self,
        in_channels: Sequence[int],
        fpn_dim: int = 128,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1) for c in in_channels])
        self.smooth = nn.ModuleList([ConvBNReLU(fpn_dim, fpn_dim) for _ in in_channels])
        self.se = nn.ModuleList([SEBlock(fpn_dim) if use_se else nn.Identity() for _ in in_channels])
        self.out_conv = nn.Sequential(
            ConvBNReLU(fpn_dim, fpn_dim),
            nn.Conv2d(fpn_dim, 1, 1),
        )
        self.fpn_dim = fpn_dim
        # Rare-positive prior (~1–2% of pixels): bias final logit so training
        # does not collapse to the all-negative solution.
        prior = 0.02
        bias = -math.log((1.0 - prior) / prior)
        nn.init.xavier_uniform_(self.out_conv[-1].weight)
        nn.init.constant_(self.out_conv[-1].bias, bias)

    def forward(self, features: List[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        # features low→high resolution order expected? We take last as deepest
        feats = [lat(f) for lat, f in zip(self.laterals, features)]
        for i in range(len(feats) - 2, -1, -1):
            up = F.interpolate(feats[i + 1], size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            feats[i] = self.se[i](feats[i] + up)
            feats[i] = self.smooth[i](feats[i])
        # Use highest-res fused map
        x = feats[0]
        x = self.out_conv(x)
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return x
