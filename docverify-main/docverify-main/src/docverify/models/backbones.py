"""timm backbone wrappers + positional embedding interpolation."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def interpolate_pos_embed(pos_embed: torch.Tensor, new_grid: int, num_prefix: int = 1) -> torch.Tensor:
    """Resize ViT-style pos embed (1, 1+N, C) to new square grid."""
    if pos_embed.ndim != 3:
        return pos_embed
    emb = pos_embed
    prefix = emb[:, :num_prefix]
    tokens = emb[:, num_prefix:]
    n = tokens.shape[1]
    old_grid = int(n**0.5)
    if old_grid * old_grid != n or old_grid == new_grid:
        return pos_embed
    dim = tokens.shape[-1]
    tokens = tokens.reshape(1, old_grid, old_grid, dim).permute(0, 3, 1, 2)
    tokens = F.interpolate(tokens, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    tokens = tokens.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, dim)
    return torch.cat([prefix, tokens], dim=1)


class TimmEncoder(nn.Module):
    """Feature pyramid encoder via timm ``features_only`` when available."""

    def __init__(
        self,
        name: str = "swin_tiny_patch4_window7_224",
        pretrained: bool = True,
        img_size: int = 384,
        out_indices: Tuple[int, ...] = (0, 1, 2, 3),
    ) -> None:
        super().__init__()
        import timm

        self.name = name
        self.img_size = img_size
        self.out_indices = out_indices

        # Prefer features_only hierarchical extractors
        try:
            self.model = timm.create_model(
                name,
                pretrained=pretrained,
                features_only=True,
                out_indices=out_indices,
                img_size=img_size if "swin" in name or "vit" in name else None,
            )
            self.feature_channels: List[int] = list(self.model.feature_info.channels())
            self._mode = "features_only"
        except Exception:
            # Fallback: ResNet-style layer hooks
            self.model = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="")
            self._mode = "resnet_like"
            # Guess channels for common resnets
            if "resnet50" in name:
                self.feature_channels = [256, 512, 1024, 2048]
            else:
                self.feature_channels = [64, 128, 256, 512]

        # Pos-embed interpolation note for ViT at non-native size
        if "vit" in name and hasattr(self.model, "patch_embed"):
            self._maybe_resize_vit_pos(img_size)

    def _maybe_resize_vit_pos(self, img_size: int) -> None:
        m = self.model
        if not hasattr(m, "pos_embed"):
            return
        patch = getattr(m.patch_embed, "patch_size", None)
        if patch is None:
            return
        ps = patch[0] if isinstance(patch, (tuple, list)) else int(patch)
        new_grid = img_size // ps
        with torch.no_grad():
            m.pos_embed.copy_(interpolate_pos_embed(m.pos_embed, new_grid))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self._mode == "features_only":
            feats = self.model(x)
            # timm Swin sometimes yields NHWC. Prefer matching known channel list.
            out = []
            for i, f in enumerate(feats):
                if f.ndim != 4:
                    out.append(f)
                    continue
                # NCHW if channel dim matches feature_info; else try NHWC
                exp_c = self.feature_channels[i] if i < len(self.feature_channels) else None
                if exp_c is not None and f.shape[1] == exp_c:
                    pass  # already NCHW
                elif exp_c is not None and f.shape[-1] == exp_c:
                    f = f.permute(0, 3, 1, 2).contiguous()
                elif f.shape[1] not in self.feature_channels and f.shape[-1] in self.feature_channels:
                    f = f.permute(0, 3, 1, 2).contiguous()
                out.append(f)
            return out

        # Manual resnet stages
        m = self.model
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.act1(x) if hasattr(m, "act1") else m.relu(x)
        x = m.maxpool(x)
        f1 = m.layer1(x)
        f2 = m.layer2(f1)
        f3 = m.layer3(f2)
        f4 = m.layer4(f3)
        return [f1, f2, f3, f4]
