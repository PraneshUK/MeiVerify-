"""
Train Stage B - the tampering segmentation model.

Usage:
    python train.py --csv Data/train/train_real.csv --val_csv Data/train/val_real.csv \
                    --image_root Data/train --epochs 60 --size 512 \
                    --backbone resnet34 --no_amp

Loss = BCE + Dice. Dice is essential here because tampered pixels are a tiny
fraction of the page (severe class imbalance); plain BCE collapses to
predicting "clean" everywhere.

To reuse your existing ResNet classifier as the encoder, pass
--init_classifier /path/to/resnet_classifier.pth
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from model import ResNetUNet, load_classifier_encoder
from dataset import TamperSegDataset
from forensics import stack_num_channels


def dice_loss(logits, targets, eps=1.0):
    probs = torch.sigmoid(logits)
    num = 2 * (probs * targets).sum(dim=(1, 2, 3)) + eps
    den = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + eps
    return (1 - num / den).mean()


def pixel_counts(logits, targets, thresh=0.5):
    """Per-batch TP/FP/FN pixel counts.

    Val F1 is computed from counts aggregated over the whole epoch, not as a
    mean of per-batch F1s - F1 isn't linear, and a batch that happens to hold
    few or no tampered pixels scores ~0 even for a perfect model, dragging a
    batch-averaged metric down by an amount that depends on batch order.
    """
    preds = (torch.sigmoid(logits) >= thresh).float()
    tp = float((preds * targets).sum())
    fp = float((preds * (1 - targets)).sum())
    fn = float(((1 - preds) * targets).sum())
    return tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--csv_weights", default=None,
                    help="per-CSV mixing weights matching --csv's comma list "
                         "(e.g. '1.0,1.0'). Each CSV gets a batch share "
                         "proportional to its weight regardless of row count, "
                         "so a large added dataset can't swamp a small curated "
                         "one. Default: uniform over rows (old behavior).")
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--val_csv", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--no_rgb", action="store_true",
                    help="feed forensic streams only (no RGB channels)")
    ap.add_argument("--init_classifier", default=None,
                    help="path to an existing ResNet classifier checkpoint")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--no_amp", action="store_true",
                    help="disable mixed precision (AMP is on by default on CUDA, "
                         "but produced NaN train_loss from epoch 1 on a GTX 1660 "
                         "Ti / torch 2.13+cu130 - if loss goes NaN, use this)")
    ap.add_argument("--cache_dir", default=None,
                    help="cache built forensic stacks here (.npy) so an "
                         "N-epoch run does Stage-A work once, not per epoch "
                         "(training-set caching is disabled automatically "
                         "under --reencode_jitter)")
    ap.add_argument("--srm_norm", default="per_image",
                    choices=["per_image", "fixed"],
                    help="SRM residual normalization. 'fixed' maps identical "
                         "residuals to identical values across images "
                         "(preferred for new models, see forensics.py); "
                         "'per_image' matches all existing checkpoints. "
                         "Stored in the checkpoint so inference matches.")
    ap.add_argument("--reencode_jitter", default=None,
                    help="'LO,HI' - draw the pre-stack JPEG re-encode quality "
                         "uniformly from [LO, HI] per training sample instead "
                         "of the fixed default, so the model cannot overfit "
                         "one compression history (e.g. '75,95'). Training "
                         "set only; validation stays deterministic.")
    ap.add_argument("--resume", default=None,
                    help="resume from a <out>_last.pth checkpoint (restores "
                         "model, optimizer, scheduler, AMP scaler, epoch, best "
                         "val F1); overrides --init_classifier")
    ap.add_argument("--out", default="checkpoints/tamper_seg.pth")
    args = ap.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    include_rgb = not args.no_rgb
    in_ch = stack_num_channels(include_rgb)

    model = ResNetUNet(in_channels=in_ch, backbone=args.backbone,
                       pretrained=True).to(device)
    if args.init_classifier:
        try:
            sd = torch.load(args.init_classifier, map_location="cpu",
                            weights_only=True)
        except Exception:
            # older pickled checkpoint formats; acceptable for your own files
            sd = torch.load(args.init_classifier, map_location="cpu",
                            weights_only=False)
        sd = sd.get("state_dict", sd)
        load_classifier_encoder(model, sd)

    jitter = None
    train_cache = args.cache_dir
    if args.reencode_jitter:
        jitter = tuple(int(v) for v in args.reencode_jitter.split(","))
        if train_cache:
            print("NOTE: --reencode_jitter randomizes the forensic stack per "
                  "sample; disabling --cache_dir for the training set (the "
                  "validation set still caches).")
            train_cache = None

    train_ds = TamperSegDataset(args.csv, args.image_root, size=args.size,
                                include_rgb=include_rgb, geometric_aug=True,
                                cache_dir=train_cache,
                                csv_weights=args.csv_weights,
                                srm_norm=args.srm_norm,
                                reencode_jitter=jitter)
    if train_ds.row_weights is not None:
        # sample with replacement so each CSV's share follows its weight even
        # when a high-weight CSV has few rows; epoch length stays len(dataset)
        sampler = WeightedRandomSampler(
            torch.as_tensor(train_ds.row_weights, dtype=torch.double),
            num_samples=len(train_ds), replacement=True)
        train_dl = DataLoader(train_ds, batch_size=args.batch, sampler=sampler,
                              num_workers=args.num_workers, pin_memory=True,
                              drop_last=True)
    else:
        train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              drop_last=True)

    val_dl = None
    if args.val_csv:
        val_ds = TamperSegDataset(args.val_csv, args.image_root, size=args.size,
                                  include_rgb=include_rgb, geometric_aug=False,
                                  cache_dir=args.cache_dir,
                                  srm_norm=args.srm_norm)
        val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_amp = device == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    def _config():
        # the config the weights depend on, so infer.py/evaluate.py can rebuild
        # the exact model without the user re-supplying matching flags.
        # srm_norm travels with the weights: inference must build the forensic
        # stack with the same normalization the model was trained on.
        return {"backbone": args.backbone, "in_channels": in_ch,
                "include_rgb": include_rgb, "srm_norm": args.srm_norm}

    def save_weights(path):
        # lean checkpoint for distribution (best/final) - weights + config only
        torch.save({"state_dict": model.state_dict(), **_config()}, path)

    def save_full(path, epoch, best_f1):
        # resumable checkpoint (<out>_last.pth): also carries optimizer,
        # scheduler, AMP scaler, and progress so a killed run can pick up where
        # it left off. load_model reads only state_dict/config, so this stays
        # loadable for inference too.
        torch.save({"state_dict": model.state_dict(), **_config(),
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch,
                    "best_f1": best_f1, "total_epochs": args.epochs}, path)

    last_path = os.path.splitext(args.out)[0] + "_last.pth"
    start_epoch = 1
    best_f1 = -1.0  # so the first val epoch always saves, even at f1 == 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_f1 = float(ckpt.get("best_f1", -1.0))
        print(f"resumed from {args.resume}: starting at epoch {start_epoch}, "
              f"best_f1 so far {best_f1:.4f}")
        prev_epochs = ckpt.get("total_epochs")
        if prev_epochs is not None and prev_epochs != args.epochs:
            print(f"WARNING: --epochs {args.epochs} differs from the resumed "
                  f"run's {prev_epochs}. CosineAnnealingLR was fit to "
                  f"T_max={prev_epochs}, so the restored LR schedule no longer "
                  f"matches --epochs (the decay curve will be distorted). Re-run "
                  f"with --epochs {prev_epochs} to preserve it, or accept the "
                  f"altered LR schedule.")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device, enabled=use_amp):
                logits = model(x)
                loss = bce(logits, y) + dice_loss(logits, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
        sched.step()
        print(f"epoch {epoch:03d}  train_loss {running / len(train_dl):.4f}")

        if val_dl:
            model.eval()
            tp = fp = fn = 0.0
            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(device), y.to(device)
                    btp, bfp, bfn = pixel_counts(model(x), y)
                    tp += btp; fp += bfp; fn += bfn
            f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
            print(f"           val_pixel_f1 {f1:.4f}")
            if f1 > best_f1:
                best_f1 = f1
                save_weights(args.out)
                print(f"           saved best -> {args.out}")

        # write the resumable checkpoint last, so best_f1 above is reflected in it
        save_full(last_path, epoch, best_f1)

    if not val_dl:
        save_weights(args.out)
        print(f"saved final -> {args.out}")


if __name__ == "__main__":
    main()
