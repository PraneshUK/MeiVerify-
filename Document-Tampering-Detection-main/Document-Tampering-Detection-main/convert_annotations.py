"""
Convert common annotation formats into the Stage-B training CSV.

Stage B (dataset.py / train.py / evaluate.py) consumes one format only: a CSV
with columns `Path, Polygon` (Tianchi style; Polygon is a JSON list of
polygons, `[]` for genuine images). Everything else in the wild - Roboflow
YOLO exports like the d1 certificate set, COCO instance JSON, binary mask
PNGs - needs converting first. This script is that adapter layer, so a new
dataset becomes trainable in one command instead of requiring the
paired-diff labeler (make_real_dataset.py) or hand-rewritten CSVs.

Formats:
  yolo   one .txt per image with "class cx cy w h" (normalized). Boxes become
         4-point rectangles. Labels are found by the YOLO convention
         (images/ -> labels/) unless --labels is given.
  coco   a COCO instances JSON: uses each annotation's segmentation polygons
         when present, else its bbox.
  masks  a directory of binary mask images (same stem as the image): contours
         above --mask_thresh become polygons.

Class filtering (yolo/coco): pass --classes with the names or ids that mean
"tampered" (e.g. --classes fake for the d1 set, whose 'true' boxes mark
*genuine* fields). Boxes of other classes are ignored; an image left with no
boxes gets Polygon [] (a genuine sample). Omitting --classes keeps every
class and warns if more than one exists.

Paths in the output CSV are relative to --image_root, so the CSV plugs
straight into `train.py --image_root ...` / `evaluate.py --image_root ...`.
An optional --doctype writes a Doctype column, which evaluate.py prefers
over parsing the filename for its per-doctype breakdown.

IMPORTANT: converting labels does not make images forensically trainable.
Resized / re-encoded exports (Roboflow does both) destroy the ELA/SRM signal
Stage B learns from - run check_forensic_validity.py on the images first; if
they fail, train the visual detector (see make_forgery_detector_splits.py)
instead of Stage B.

Usage:
    python convert_annotations.py yolo \
        --images "Data/second dataset d1Certificate forgery detection/train/images" \
        --classes fake --names fake,true \
        --image_root "Data/second dataset d1Certificate forgery detection" \
        --out d1_train.csv
    python convert_annotations.py coco --json instances.json \
        --image_root Data/newset --out newset.csv --classes tampered
    python convert_annotations.py masks --images Data/newset/images \
        --masks Data/newset/masks --image_root Data/newset --out newset.csv
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np
import pandas as pd

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _rect_polygon(x0, y0, x1, y1):
    return [[int(round(x0)), int(round(y0))], [int(round(x1)), int(round(y0))],
            [int(round(x1)), int(round(y1))], [int(round(x0)), int(round(y1))]]


def _rel_path(path, image_root):
    return os.path.relpath(os.path.abspath(path),
                           os.path.abspath(image_root)).replace(os.sep, "/")


def _write_csv(rows, out, doctype=None):
    df = pd.DataFrame(rows, columns=["Path", "Polygon"])
    if doctype:
        df["Doctype"] = doctype
    df.to_csv(out, index=False)
    n_tampered = int((df["Polygon"] != "[]").sum())
    print(f"wrote {len(df)} rows ({n_tampered} with tamper polygons, "
          f"{len(df) - n_tampered} genuine) -> {out}")


def _parse_classes(classes_arg, names):
    """Resolve --classes (names or ids, comma-separated) to a set of int ids.
    Returns None to mean 'keep every class'."""
    if not classes_arg:
        return None
    keep = set()
    for tok in classes_arg.split(","):
        tok = tok.strip()
        if tok.isdigit():
            keep.add(int(tok))
        elif names and tok in names:
            keep.add(names.index(tok))
        else:
            raise SystemExit(f"--classes entry {tok!r} is not an id and not in "
                             f"--names {names}")
    return keep


# ---------------------------------------------------------------------------
# YOLO
# ---------------------------------------------------------------------------
def convert_yolo(images_dirs, labels_dir, image_root, keep_ids):
    rows = []
    n_labels_missing = 0
    seen_classes = set()
    for images_dir in images_dirs:
        img_paths = sorted(p for p in glob.glob(os.path.join(images_dir, "*"))
                           if p.lower().endswith(IMG_EXTS))
        if not img_paths:
            raise SystemExit(f"no images found under {images_dir}")
        for img_path in img_paths:
            lab_dir = labels_dir or os.path.join(
                os.path.dirname(images_dir.rstrip("/\\")), "labels")
            lab_path = os.path.join(
                lab_dir, os.path.splitext(os.path.basename(img_path))[0] + ".txt")

            polys = []
            if os.path.exists(lab_path):
                img = cv2.imread(img_path, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                H, W = img.shape[:2]
                with open(lab_path) as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        cls = int(float(parts[0]))
                        seen_classes.add(cls)
                        if keep_ids is not None and cls not in keep_ids:
                            continue
                        cx, cy, bw, bh = (float(v) for v in parts[1:5])
                        x0, y0 = (cx - bw / 2) * W, (cy - bh / 2) * H
                        x1, y1 = (cx + bw / 2) * W, (cy + bh / 2) * H
                        polys.append(_rect_polygon(max(0, x0), max(0, y0),
                                                   min(W, x1), min(H, y1)))
            else:
                n_labels_missing += 1
            rows.append({"Path": _rel_path(img_path, image_root),
                         "Polygon": json.dumps(polys)})
    if n_labels_missing:
        print(f"note: {n_labels_missing} images had no label file "
              f"(treated as genuine, Polygon [])")
    if keep_ids is None and len(seen_classes) > 1:
        print(f"WARNING: dataset has classes {sorted(seen_classes)} and no "
              f"--classes filter - ALL boxes were treated as tampered. If some "
              f"classes mark genuine content (e.g. d1's 'true'), re-run with "
              f"--classes.")
    return rows


# ---------------------------------------------------------------------------
# COCO
# ---------------------------------------------------------------------------
def convert_coco(json_path, image_root, classes_arg):
    with open(json_path) as f:
        coco = json.load(f)
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    keep_names = ({t.strip() for t in classes_arg.split(",")}
                  if classes_arg else None)
    if keep_names is not None:
        unknown = keep_names - set(cats.values())
        if unknown:
            raise SystemExit(f"--classes {sorted(unknown)} not in COCO "
                             f"categories {sorted(cats.values())}")

    polys_per_image = {img["id"]: [] for img in coco["images"]}
    for ann in coco.get("annotations", []):
        if keep_names is not None and cats.get(ann["category_id"]) not in keep_names:
            continue
        seg = ann.get("segmentation")
        if isinstance(seg, list) and seg and isinstance(seg[0], list):
            for flat in seg:  # [x1,y1,x2,y2,...] per polygon
                pts = [[int(round(flat[i])), int(round(flat[i + 1]))]
                       for i in range(0, len(flat) - 1, 2)]
                if len(pts) >= 3:
                    polys_per_image[ann["image_id"]].append(pts)
        elif ann.get("bbox"):
            x, y, w, h = ann["bbox"]
            polys_per_image[ann["image_id"]].append(_rect_polygon(x, y, x + w, y + h))

    if keep_names is None and len(cats) > 1:
        print(f"WARNING: COCO file has categories {sorted(cats.values())} and "
              f"no --classes filter - ALL annotations were treated as tampered.")

    rows = []
    for img in coco["images"]:
        rows.append({"Path": img["file_name"].replace(os.sep, "/"),
                     "Polygon": json.dumps(polys_per_image[img["id"]])})
    return rows


# ---------------------------------------------------------------------------
# Binary masks
# ---------------------------------------------------------------------------
def convert_masks(images_dir, masks_dir, image_root, mask_thresh=127,
                  approx_eps=2.0, min_area=16):
    mask_by_stem = {}
    for p in glob.glob(os.path.join(masks_dir, "*")):
        if p.lower().endswith(IMG_EXTS):
            mask_by_stem[os.path.splitext(os.path.basename(p))[0]] = p

    rows = []
    n_no_mask = 0
    for img_path in sorted(glob.glob(os.path.join(images_dir, "*"))):
        if not img_path.lower().endswith(IMG_EXTS):
            continue
        stem = os.path.splitext(os.path.basename(img_path))[0]
        polys = []
        mask_path = mask_by_stem.get(stem)
        if mask_path:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                binary = (mask > mask_thresh).astype(np.uint8)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                for c in contours:
                    if cv2.contourArea(c) < min_area:
                        continue
                    approx = cv2.approxPolyDP(c, approx_eps, True)
                    if len(approx) >= 3:
                        polys.append([[int(p[0][0]), int(p[0][1])]
                                      for p in approx])
        else:
            n_no_mask += 1
        rows.append({"Path": _rel_path(img_path, image_root),
                     "Polygon": json.dumps(polys)})
    if n_no_mask:
        print(f"note: {n_no_mask} images had no mask file "
              f"(treated as genuine, Polygon [])")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="format", required=True)

    y = sub.add_parser("yolo", help="YOLO txt labels -> Polygon CSV")
    y.add_argument("--images", required=True,
                   help="images directory (comma-separated for several splits)")
    y.add_argument("--labels", default=None,
                   help="labels directory (default: sibling 'labels' of each "
                        "images dir, the YOLO convention)")
    y.add_argument("--classes", default=None,
                   help="class names or ids that mean 'tampered', comma-"
                        "separated (e.g. 'fake'); others are dropped")
    y.add_argument("--names", default=None,
                   help="ordered class names from data.yaml (e.g. 'fake,true'), "
                        "needed to resolve --classes given as names")

    c = sub.add_parser("coco", help="COCO instances JSON -> Polygon CSV")
    c.add_argument("--json", required=True, dest="json_path")
    c.add_argument("--classes", default=None,
                   help="category names that mean 'tampered', comma-separated")

    m = sub.add_parser("masks", help="binary mask images -> Polygon CSV")
    m.add_argument("--images", required=True)
    m.add_argument("--masks", required=True,
                   help="mask images named like their image (same stem)")
    m.add_argument("--mask_thresh", type=int, default=127)

    for p in (y, c, m):
        p.add_argument("--image_root", required=True,
                       help="root the CSV's Path column is relative to (use "
                            "the same value as train.py/evaluate.py "
                            "--image_root)")
        p.add_argument("--out", required=True, help="output CSV path")
        p.add_argument("--doctype", default=None,
                       help="optional constant Doctype column for "
                            "evaluate.py's per-doctype breakdown")

    args = ap.parse_args()
    if args.format == "yolo":
        names = args.names.split(",") if args.names else None
        keep = _parse_classes(args.classes, names)
        rows = convert_yolo(args.images.split(","), args.labels,
                            args.image_root, keep)
    elif args.format == "coco":
        rows = convert_coco(args.json_path, args.image_root, args.classes)
    else:
        rows = convert_masks(args.images, args.masks, args.image_root,
                             mask_thresh=args.mask_thresh)
    _write_csv(rows, args.out, doctype=args.doctype)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        # Self-test (no arguments): synthesize one tiny dataset per format in a
        # temp dir and check the produced polygons rasterize where expected.
        import tempfile
        from dataset import parse_polygons, polygons_to_mask

        with tempfile.TemporaryDirectory() as td:
            # --- yolo: one 100x200 image, one 'fake' box + one 'true' box ----
            os.makedirs(os.path.join(td, "images"))
            os.makedirs(os.path.join(td, "labels"))
            img = np.zeros((100, 200, 3), np.uint8)
            cv2.imwrite(os.path.join(td, "images", "a.jpg"), img)
            with open(os.path.join(td, "labels", "a.txt"), "w") as f:
                f.write("0 0.25 0.5 0.1 0.2\n"   # fake: cx=50,cy=50,w=20,h=20
                        "1 0.75 0.5 0.1 0.2\n")  # true: must be dropped
            rows = convert_yolo([os.path.join(td, "images")], None, td, {0})
            polys = parse_polygons(rows[0]["Polygon"])
            assert len(polys) == 1, "class filter must drop the 'true' box"
            mask = polygons_to_mask(polys, 100, 200)
            assert mask[50, 50] == 1 and mask[50, 150] == 0
            print("yolo adapter OK")

            # --- coco: same box as a bbox annotation ------------------------
            coco = {"images": [{"id": 1, "file_name": "images/a.jpg"}],
                    "annotations": [{"image_id": 1, "category_id": 7,
                                     "bbox": [40, 40, 20, 20]}],
                    "categories": [{"id": 7, "name": "tampered"}]}
            cj = os.path.join(td, "coco.json")
            with open(cj, "w") as f:
                json.dump(coco, f)
            rows = convert_coco(cj, td, "tampered")
            mask = polygons_to_mask(parse_polygons(rows[0]["Polygon"]), 100, 200)
            assert mask[50, 50] == 1 and mask[10, 10] == 0
            print("coco adapter OK")

            # --- masks: white rectangle -> polygon --------------------------
            os.makedirs(os.path.join(td, "masks"))
            m = np.zeros((100, 200), np.uint8)
            m[40:60, 40:60] = 255
            cv2.imwrite(os.path.join(td, "masks", "a.png"), m)
            rows = convert_masks(os.path.join(td, "images"),
                                 os.path.join(td, "masks"), td)
            mask = polygons_to_mask(parse_polygons(rows[0]["Polygon"]), 100, 200)
            assert mask[50, 50] == 1 and mask[50, 150] == 0
            print("masks adapter OK")
        print("OK")
