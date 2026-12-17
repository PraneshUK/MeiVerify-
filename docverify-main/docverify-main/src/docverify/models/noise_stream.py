"""SRM high-pass filters + Bayar constrained convolution (noise stream)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def srm_filters() -> torch.Tensor:
    """Three fixed 5×5 SRM high-pass kernels (output channels = 3 * input RGB).

    Applied depthwise-style per RGB channel → 9 maps, then we keep 3 by averaging
    across color or apply as 3 filters on grayscale. Here: convert RGB→gray
    then 3 filters → 3 channels (classic forensics setup).
    """
    # From Fridrich / Zhou et al. common SRM subset
    f1 = torch.tensor(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    f2 = torch.tensor(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=torch.float32,
    )
    f3 = torch.tensor(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    kernels = torch.stack([f1, f2, f3], dim=0)  # 3x5x5
    return kernels


class BayarConv2d(nn.Module):
    """Constrained convolution: center tap fixed at -1; remaining weights sum to 1.

    Re-normalization is applied via ``renormalize()`` which must be called after
    every optimizer step (also registered as a post-step hook helper).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3, kernel_size: int = 5) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Bayar kernel_size must be odd")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        # Learnable weights excluding the hard constraint enforcement storage
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.xavier_uniform_(self.weight)
        self.renormalize()

    @torch.no_grad()
    def renormalize(self) -> None:
        """Enforce center = -1 and remaining taps sum to 1 (per out,in kernel)."""
        w = self.weight.data
        c = self.kernel_size // 2
        # Zero center, normalize rest to sum 1, then set center -1
        w[:, :, c, c] = 0.0
        rest_sum = w.view(w.size(0), w.size(1), -1).sum(dim=-1)  # (O, I)
        # Avoid div-by-zero; keep sign of sum so negative sums still renormalize
        rest_sum = torch.where(rest_sum.abs() < 1e-8, torch.ones_like(rest_sum), rest_sum)
        w.div_(rest_sum.view(w.size(0), w.size(1), 1, 1))
        w[:, :, c, c] = -1.0
        # Hard re-write in case of non-finite
        if not torch.isfinite(w).all():
            nn.init.xavier_uniform_(w)
            w[:, :, c, c] = 0.0
            rest_sum = w.view(w.size(0), w.size(1), -1).sum(dim=-1)
            rest_sum = torch.where(rest_sum.abs() < 1e-8, torch.ones_like(rest_sum), rest_sum)
            w.div_(rest_sum.view(w.size(0), w.size(1), 1, 1))
            w[:, :, c, c] = -1.0
        self.weight.data.copy_(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight, bias=None, stride=1, padding=self.padding)

    def register_optimizer_hook(self, optimizer: torch.optim.Optimizer) -> None:
        """Attach post-step hook so constraints hold after every update."""

        def _hook(*_args, **_kwargs) -> None:
            # PyTorch step_post_hook may pass (optim,) or (optim, args, kwargs)
            self.renormalize()

        optimizer.register_step_post_hook(_hook)


class SRMConv(nn.Module):
    """Fixed SRM filters on luminance."""

    def __init__(self) -> None:
        super().__init__()
        k = srm_filters()  # 3x5x5
        # Depthwise-ish: apply each filter to grayscale → 3 ch
        weight = k.unsqueeze(1)  # 3x1x5x5
        self.register_buffer("weight", weight)
        self.padding = 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B,3,H,W → grayscale
        gray = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3])
        return F.conv2d(gray, self.weight, padding=self.padding)


class NoiseStream(nn.Module):
    """Bayar + SRM → concat → small conv trunk."""

    def __init__(self, out_channels: int = 64, bayar_out: int = 3) -> None:
        super().__init__()
        self.bayar = BayarConv2d(3, bayar_out, kernel_size=5)
        self.srm = SRMConv()
        in_ch = bayar_out + 3
        self.trunk = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bayar(x)
        s = self.srm(x)
        z = torch.cat([b, s], dim=1)
        return self.trunk(z)

    def register_bayar_hook(self, optimizer: torch.optim.Optimizer) -> None:
        self.bayar.register_optimizer_hook(optimizer)
