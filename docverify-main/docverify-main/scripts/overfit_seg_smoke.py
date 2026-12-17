"""Overfit a handful of positive crops — must drive pixel-F1 above 0."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from docverify.data.datasets import TamperDataset
from docverify.data.transforms import build_train_transform
from docverify.eval.metrics import binary_f1
from docverify.models.detector import build_model
from docverify.train.losses import DetectorLoss
from docverify.train.train_detector import _collate
from docverify.utils.config import load_config


def main() -> int:
    cfg = load_config("configs/detector/rgb_only_vit.yaml", profile="t4")
    ds = TamperDataset(
        "data",
        "train",
        transform=build_train_transform(384),
        as_tensor=True,
        relabel_empty_crops=True,
    )
    idx = []
    for i in range(len(ds)):
        if float(ds[i]["mask"].sum()) > 100:
            idx.append(i)
        if len(idx) >= 16:
            break
    print("pos samples", len(idx))
    loader = DataLoader(Subset(ds, idx), batch_size=2, shuffle=True, collate_fn=_collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = DetectorLoss(lambda_seg=2.0, lambda_cls=0.5)

    for step in range(60):
        model.train()
        last = None
        for batch in loader:
            img = batch["image"].to(device)
            lab = batch["label"].to(device)
            mask = batch["mask"].to(device)
            out = model(img)
            losses = loss_fn(out, mask, lab)
            opt.zero_grad()
            losses["loss"].backward()
            opt.step()
            last = losses
        if step % 15 == 0 and last is not None:
            model.eval()
            with torch.no_grad():
                batch = next(iter(loader))
                img = batch["image"].to(device)
                mask_np = batch["mask"].numpy()
                out = model(img)
                prob = torch.sigmoid(out["seg_logit"]).cpu().numpy()
                f1s = [
                    binary_f1(prob[i, 0], mask_np[i], thr=t)
                    for i in range(len(mask_np))
                    for t in (0.3, 0.5)
                ]
                print(
                    f"step {step} loss={last['loss'].item():.3f} "
                    f"seg={last['loss_seg'].item():.3f} "
                    f"pmax={prob.max():.3f} meanf1={float(np.mean(f1s)):.3f}"
                )
    print("overfit_done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
