"""Bayar constrained conv: after step, centre=-1 and rest sum to 1."""

from __future__ import annotations

import torch
import torch.nn as nn

from docverify.models.noise_stream import BayarConv2d


def test_bayar_constraint_after_step():
    layer = BayarConv2d(3, 2, kernel_size=5)
    x = torch.randn(2, 3, 32, 32)
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    layer.register_optimizer_hook(opt)

    # Corrupt weights then step
    with torch.no_grad():
        layer.weight.add_(0.5)
    y = layer(x).sum()
    y.backward()
    opt.step()

    w = layer.weight.detach()
    c = 2
    assert torch.allclose(w[:, :, c, c], torch.full_like(w[:, :, c, c], -1.0), atol=1e-5)
    w2 = w.clone()
    w2[:, :, c, c] = 0
    rest = w2.view(w2.size(0), w2.size(1), -1).sum(dim=-1)
    assert torch.allclose(rest, torch.ones_like(rest), atol=1e-4)
