"""
Re-split a Roboflow-exported YOLO dataset (e.g. the d1 certificate set) for
the fake/true field detector.

Roboflow's own train/valid/test split does not group by source document: it
applied its own augmentation to each of ~43 unique pages, then scattered the
augmented copies across all three splits (e.g. "Upto-4th-Sem-Markscard_page-
0003" appears in train, valid, AND test). Any model evaluated on that split
would be scored partly on documents it already saw augmented copies of during
training - the same leakage dataset.group_split() exists to prevent for
Stage B. This regroups by source-document id and writes YOLO-format image
list files (train_grouped.txt/val_grouped.txt/test_grouped.txt) that
ultralytics can consume via a new data_grouped.yaml, leaving the original
Roboflow folders untouched.

List entries are written as "./<split>/images/<file>" - relative to the list
file's own directory (the ultralytics loader expands a leading "./" against
the txt file's parent) - so moving or renaming the dataset folder does not
invalidate the splits, which is exactly what broke the previous
absolute-path lists when the folder was renamed.

Usage:
    python make_forgery_detector_splits.py \
        --root "Data/second dataset d1Certificate forgery detection"
"""

import argparse
import os
import re
import numpy as np

DEFAULT_ROOT = os.path.join("Data", "second dataset d1Certificate forgery detection")
SPLITS = ["train", "valid", "test"]
_STEM_RE = re.compile(r"_(jpg|png)\.rf\..*$")


def doc_id(filename):
    return _STEM_RE.sub("", filename)


def main(root=DEFAULT_ROOT, val_frac=0.15, test_frac=0.15, seed=42):
    records = []  # (path relative to root, group_id)
    for split in SPLITS:
        img_dir = os.path.join(root, split, "images")
        if not os.path.isdir(img_dir):
            raise SystemExit(f"missing {img_dir} - is --root a Roboflow YOLO export?")
        for fname in sorted(os.listdir(img_dir)):
            records.append((f"./{split}/images/{fname}", doc_id(fname)))

    groups = np.array([g for _, g in records])
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)

    n_test = max(1, int(round(len(uniq) * test_frac)))
    n_val = max(1, int(round(len(uniq) * val_frac)))
    test_groups = set(uniq[:n_test].tolist())
    val_groups = set(uniq[n_test:n_test + n_val].tolist())

    out = {"train": [], "val": [], "test": []}
    for path, g in records:
        if g in test_groups:
            out["test"].append(path)
        elif g in val_groups:
            out["val"].append(path)
        else:
            out["train"].append(path)

    for name, paths in out.items():
        list_path = os.path.join(root, f"{name}_grouped.txt")
        with open(list_path, "w") as f:
            f.write("\n".join(paths) + "\n")
        print(f"{name}: {len(paths)} images, {len(set(doc_id(os.path.basename(p)) for p in paths))} unique docs -> {list_path}")

    yaml_path = os.path.join(root, "data_grouped.yaml")
    with open(yaml_path, "w") as f:
        f.write(
            f"path: {os.path.abspath(root)}\n"
            "train: train_grouped.txt\n"
            "val: val_grouped.txt\n"
            "test: test_grouped.txt\n"
            "\n"
            "nc: 2\n"
            "names: ['fake', 'true']\n"
        )
    print(f"\nwrote {yaml_path}")
    print("(re-run this script if the dataset folder moves: the txt lists are "
          "move-proof, but data_grouped.yaml pins the dataset root by absolute "
          "path so ultralytics finds it regardless of datasets_dir)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT,
                    help="Roboflow YOLO export folder (contains train/valid/test)")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(root=a.root, val_frac=a.val_frac, test_frac=a.test_frac, seed=a.seed)
