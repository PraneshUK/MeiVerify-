"""
Build a *synthetic* Stage B training CSV from the raw Data/train folder.

NOTE - this is now the fallback path. The current model trains on real-pair
diff labels from make_real_dataset.py --accept_ocr_diff, which beat the
synth+real mix outright (val pixel F1 0.751 -> 0.918); synthetic data is no
longer in its training set. Use this when you have genuine documents but no
tampered/authentic pairs to diff.

It synthesizes tampered pairs from the authentic images with
dataset.synth_tamper() - the mask is known exactly by construction - and
emits a Tianchi-format CSV (Path, Polygon) that train.py / TamperSegDataset
expects.

Usage:
    python make_synth_dataset.py --root Data/train --val_frac 0.15
"""

import argparse
import glob
import json
import os
import re

import cv2
import numpy as np
import pandas as pd

from dataset import synth_tamper, group_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="Data/train",
                    help="folder containing authentic/ and tampered/")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    auth_dir = os.path.join(args.root, "authentic")
    out_dir = os.path.join(args.root, "synth")
    os.makedirs(out_dir, exist_ok=True)

    auth_paths = sorted(glob.glob(os.path.join(auth_dir, "*.jpg")))
    if not auth_paths:
        raise SystemExit(f"no authentic images found under {auth_dir}")

    rows, groups = [], []
    for i, path in enumerate(auth_paths):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue

        stem = os.path.splitext(os.path.basename(path))[0]
        rel_orig = os.path.relpath(path, args.root).replace(os.sep, "/")
        rows.append({"Path": rel_orig, "Polygon": "[]"}); groups.append(stem)

        mode = ("copymove", "removal", "retype")[i % 3]
        tampered_img, mask = synth_tamper(img, mode=mode, rng=rng)

        # keep the source doc type in the filename (e.g. "degree") so tools
        # like evaluate.py can break results down per document type instead
        # of dumping every synthetic image into an "unknown" bucket.
        doctype = re.sub(r"_auth.*$", "", stem)
        out_name = f"synth_{doctype}_{mode}_{i}.jpg"
        out_path = os.path.join(out_dir, out_name)
        cv2.imwrite(out_path, tampered_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            polygon = []
        else:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            polygon = [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]

        rel_synth = os.path.relpath(out_path, args.root).replace(os.sep, "/")
        # same group as its source authentic image: a document and everything
        # derived from it must stay on the same side of the train/val split
        # (see dataset.group_split) or val metrics partly measure a
        # background the model already memorized during training.
        rows.append({"Path": rel_synth, "Polygon": json.dumps(polygon)}); groups.append(stem)

    df = pd.DataFrame(rows)
    train_df, val_df = group_split(df, groups, val_frac=args.val_frac, seed=args.seed)

    train_csv = os.path.join(args.root, "train_synth.csv")
    val_csv = os.path.join(args.root, "val_synth.csv")
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    print(f"wrote {len(train_df)} train rows -> {train_csv}")
    print(f"wrote {len(val_df)} val rows -> {val_csv}")
    print(f"synthetic tampered images -> {out_dir}")


if __name__ == "__main__":
    main()
