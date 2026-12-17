"""
Evaluate the full Stage B + Stage C pipeline against labeled tamper regions.

Reports pixel-level and token-level precision/recall/F1 (overall and broken
down per document type - from a Doctype CSV column when present, else
inferred from the filename prefix), so threshold choices (--token_thresh,
--pixel_thresh, --min_frac_hot, --combined_thresh) can be picked from
held-out data instead of eyeballing a handful of images.

The expensive per-image work (Stage-B forward pass + OCR) is done once and
cached in memory; thresholds are applied afterwards. That is what makes
--sweep cheap: it grid-searches the attribution thresholds (and the style
check on/off) over the cached predictions and prints a ranked table, instead
of re-running the model per combination.

--save_profile embeds the chosen thresholds into the checkpoint file itself
(the sweep's best combo, or the current run's settings without --sweep), so
infer.py and future evaluate.py runs pick them up automatically instead of
relying on someone re-reading the README - re-run a sweep and re-save every
time meaningful data is added.

Usage:
    python evaluate.py --csv Data/train/val_real.csv --image_root Data/train \
        --weights checkpoints/tamper_seg_real_rerun.pth
    python evaluate.py --csv Data/train/val_real.csv --image_root Data/train \
        --weights checkpoints/tamper_seg_real_rerun.pth --sweep --save_profile
"""

import argparse
import itertools
import os
import re
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

from attribution import (attribute_mask_to_boxes, detect_and_split_tokens,
                         style_outlier_scores)
from dataset import polygons_to_mask, parse_polygons
from infer import run_localizer, run_detector
from model import (load_inference_model, resolve_profile, read_profile,
                   save_profile_to_checkpoint)


def _prf1(tp, fp, fn, eps=1e-9):
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    return prec, rec, f1


def _token_prf1(t, eps=1e-9):
    """Token metrics with mixed units, as documented: precision per flagged
    box (tok_tp / tok_fp), recall per GT region (tok_region_tp / tok_fn).

    These were previously computed from one tp counter that incremented per
    flagged BOX while fn counted per missed REGION, so several tokens hitting
    one region inflated recall (measured on the d1 test split: reported 0.400
    vs a true per-region 0.250 - it never showed on val_real, where recall is
    1.0 either way). F1 is the harmonic mean of the two corrected values.
    """
    prec = t["tok_tp"] / (t["tok_tp"] + t["tok_fp"] + eps)
    rec = t["tok_region_tp"] / (t["tok_region_tp"] + t["tok_fn"] + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    return prec, rec, f1


def _box_overlap_frac(box, mask):
    """Fraction of the box's area that overlaps positive mask pixels."""
    x, y, w, h = box
    H, W = mask.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(mask[y0:y1, x0:x1].mean())


_SYNTH_MODES = ("copymove", "removal", "retype")


def _doctype(path):
    """Recover the document type from a Path cell for per-doctype reporting.

    "degree_auth_3.jpg" / "degree_tamp_3.jpg" carry the doctype directly.
    make_synth_dataset.py's synthetic files are named
    "synth_<doctype>_<mode>_<i>.jpg" - doctype itself may contain underscores
    (e.g. "offer_letter"), so it's recovered by splitting on the known mode
    marker rather than a simple prefix regex. Data that follows neither
    convention should carry a Doctype CSV column instead (convert_annotations
    --doctype / make_real_dataset --pairs_csv write one), which collect_records
    prefers over this filename parse.
    """
    name = os.path.splitext(os.path.basename(path))[0]
    if name.startswith("synth_"):
        rest = name[len("synth_"):]
        for mode in _SYNTH_MODES:
            marker = f"_{mode}_"
            if marker in rest:
                return rest.split(marker)[0]
        return "unknown"
    m = re.match(r"([a-zA-Z_]+?)_(?:auth|tamp)", name)
    return m.group(1) if m else "unknown"


def collect_records(csv_path, image_root, weights, backbone="resnet34",
                    include_rgb=True, ocr_backend="auto", max_side=None,
                    width_ths=0.2, char_split=True, ocr_gpu=None,
                    detector=None, det_classes=("fake",), det_conf=0.25):
    """Run the threshold-independent work once per image and cache it.

    Returns (records, ckpt_profile). Each record holds everything
    score_records needs: the Stage-B probability map (float16 to halve
    memory), GT masks, the token boxes/texts from the shared front-end,
    precomputed style features, and optional external-detector boxes.
    """
    model, include_rgb, device, ckpt_profile, srm_norm = load_inference_model(
        weights, backbone=backbone, include_rgb=include_rgb)

    df = pd.concat([pd.read_csv(p) for p in csv_path.split(",")],
                   ignore_index=True)

    records = []
    n_skipped = 0
    for _, row in df.iterrows():
        rel_path = str(row["Path"])
        path = os.path.join(image_root, rel_path)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            n_skipped += 1
            continue
        h, w = img.shape[:2]
        polys = parse_polygons(row.get("Polygon", "[]"))
        doctype = str(row["Doctype"]) if "Doctype" in df.columns and \
            not pd.isna(row.get("Doctype")) else _doctype(rel_path)

        prob = run_localizer(model, img, include_rgb, device, max_side=max_side,
                             srm_norm=srm_norm)

        # Same token front-end as infer.py (width_ths + merged-box splitting),
        # so thresholds tuned here transfer to production unchanged.
        boxes, texts = detect_and_split_tokens(img, backend=ocr_backend,
                                               width_ths=width_ths,
                                               char_split=char_split,
                                               ocr_gpu=ocr_gpu)
        records.append({
            "doctype": doctype,
            "prob": prob.astype(np.float16),
            "gt_mask": polygons_to_mask(polys, h, w).astype(np.uint8),
            "poly_masks": [polygons_to_mask([p], h, w).astype(np.uint8)
                           for p in polys],
            "boxes": boxes,
            "texts": texts,
            "style": style_outlier_scores(img, boxes, texts),
            "det_boxes": (run_detector(img, detector, classes=det_classes,
                                       min_conf=det_conf)
                          if detector else None),
        })
    if n_skipped:
        # A silently reduced set would make metrics look plausible while being
        # computed over the wrong (smaller) population - e.g. a bad path prefix
        # dropping a whole doctype. Surface it instead of hiding it in a bare
        # continue.
        print(f"WARNING: skipped {n_skipped}/{len(df)} images that could not be "
              f"read (check --image_root and the CSV Path column); metrics below "
              f"cover the remaining {len(records)}.")
    return records, ckpt_profile


def score_records(records, overlap_thresh=0.15, token_thresh=0.30,
                  pixel_thresh=0.50, min_frac_hot=0.10, combined_thresh=1.5,
                  style_check=True, det_thresh=0.5, det_overlap=0.30):
    """Apply one threshold combination to cached records; returns totals."""
    totals = defaultdict(lambda: defaultdict(float))

    for rec in records:
        prob = rec["prob"].astype(np.float32)
        gt_mask = rec["gt_mask"]
        has_gt = len(rec["poly_masks"]) > 0
        doctype = rec["doctype"]

        pred_mask = (prob >= pixel_thresh).astype(np.float32)
        for key in (doctype, "ALL"):
            totals[key]["pix_tp"] += float((pred_mask * gt_mask).sum())
            totals[key]["pix_fp"] += float((pred_mask * (1 - gt_mask)).sum())
            totals[key]["pix_fn"] += float(((1 - pred_mask) * gt_mask).sum())

        results = attribute_mask_to_boxes(
            prob, rec["boxes"], rec["texts"],
            token_thresh=token_thresh, pixel_thresh=pixel_thresh,
            min_frac_hot=min_frac_hot, combined_thresh=combined_thresh,
            style_scores=rec["style"] if style_check else None,
            det_boxes=rec["det_boxes"], det_thresh=det_thresh,
            det_overlap=det_overlap)

        # Precision is token-level (each flagged box is right or wrong on its
        # own: tok_tp / tok_fp); recall is per GT region (each labeled tamper
        # polygon counts once - found or missed: tok_region_tp / tok_fn - so
        # one region covered by several flagged tokens is one hit, not
        # several). The two live in separate counters and _token_prf1 combines
        # them.
        gt_found = [False] * len(rec["poly_masks"])
        for r in results:
            if not r.tampered:
                continue
            # Precision counts a flag as correct when it lands on tampered pixels
            # at all (overlap vs the UNION gt_mask); recall credits a region only
            # when some flag overlaps that ONE polygon. The criteria differ on
            # purpose: a token straddling two adjacent polygons - high union
            # overlap, lower per-polygon overlap - is a legitimate precision hit
            # (it is on real tampered content) yet may credit neither region as
            # individually found. That asymmetry is intended, not a bug.
            hit = has_gt and _box_overlap_frac(r.box, gt_mask) >= overlap_thresh
            if hit:
                for j, pm in enumerate(rec["poly_masks"]):
                    if not gt_found[j] and _box_overlap_frac(r.box, pm) >= overlap_thresh:
                        gt_found[j] = True
            for key in (doctype, "ALL"):
                totals[key]["tok_tp" if hit else "tok_fp"] += 1
        for key in (doctype, "ALL"):
            totals[key]["tok_region_tp"] += gt_found.count(True)
            totals[key]["tok_fn"] += gt_found.count(False)
        for key in (doctype, "ALL"):
            totals[key]["n_images"] += 1
            totals[key]["n_with_gt"] += int(has_gt)

    return totals


def evaluate(csv_path, image_root, weights, backbone="resnet34", include_rgb=True,
             ocr_backend="auto", overlap_thresh=0.15, max_side=None,
             width_ths=0.2, char_split=True, style_check=True, ocr_gpu=None,
             **attr_kwargs):
    """One-shot collect + score (the pre-sweep API, kept for callers/tests)."""
    records, _ = collect_records(csv_path, image_root, weights,
                                 backbone=backbone, include_rgb=include_rgb,
                                 ocr_backend=ocr_backend, max_side=max_side,
                                 width_ths=width_ths, char_split=char_split,
                                 ocr_gpu=ocr_gpu)
    return score_records(records, overlap_thresh=overlap_thresh,
                         style_check=style_check, **attr_kwargs)


# Sweep grid: min_frac_hot spans the 0.10 default up to the 0.30-0.40 plateau
# found for the real-document model; combined_thresh brackets the 1.5 chosen
# by the original val sweep; token_thresh brackets its 0.30 default.
SWEEP_GRID = {
    "token_thresh": [0.20, 0.30, 0.40],
    "min_frac_hot": [0.10, 0.20, 0.30, 0.40],
    "combined_thresh": [1.0, 1.5, 2.0],
    "style_check": [True, False],
}


def sweep(records, base, overlap_thresh=0.15, top_k=10):
    """Grid-search attribution thresholds over cached records.

    Ranked by overall token F1, then token precision, then pixel F1 (pixel
    metrics only move with pixel_thresh, which is not swept - it defines what
    "hot" means and interacts with min_frac_hot; sweep one at a time).
    Returns the ranked list of (metrics, combo) and prints the top rows.
    """
    combos = [dict(zip(SWEEP_GRID, vals))
              for vals in itertools.product(*SWEEP_GRID.values())]
    ranked = []
    for combo in combos:
        totals = score_records(records, overlap_thresh=overlap_thresh,
                               pixel_thresh=base["pixel_thresh"],
                               det_thresh=base.get("det_thresh", 0.5),
                               det_overlap=base.get("det_overlap", 0.30),
                               **combo)
        t = totals["ALL"]
        tok_p, tok_r, tok_f1 = _token_prf1(t)
        pix_p, pix_r, pix_f1 = _prf1(t["pix_tp"], t["pix_fp"], t["pix_fn"])
        ranked.append(({"tok_p": tok_p, "tok_r": tok_r, "tok_f1": tok_f1,
                        "pix_f1": pix_f1}, combo))
    ranked.sort(key=lambda mc: (mc[0]["tok_f1"], mc[0]["tok_p"],
                                mc[0]["pix_f1"]), reverse=True)

    print(f"sweep over {len(combos)} combinations "
          f"(pixel_thresh fixed at {base['pixel_thresh']}):")
    header = (f"{'tok_F1':>7}{'tok_P':>7}{'tok_R':>7}{'pix_F1':>8}   "
              f"{'token':>6}{'frac_hot':>9}{'combined':>9}  style")
    print(header)
    print("-" * len(header))
    for m, c in ranked[:top_k]:
        print(f"{m['tok_f1']:>7.3f}{m['tok_p']:>7.3f}{m['tok_r']:>7.3f}"
              f"{m['pix_f1']:>8.3f}   {c['token_thresh']:>6.2f}"
              f"{c['min_frac_hot']:>9.2f}{c['combined_thresh']:>9.2f}"
              f"  {'on' if c['style_check'] else 'off'}")
    return ranked


def _print_report(totals):
    header = f"{'doctype':<14}{'imgs':>6}{'w/gt':>6}  " \
             f"{'pix_P':>7}{'pix_R':>7}{'pix_F1':>7}  " \
             f"{'tok_P':>7}{'tok_R':>7}{'tok_F1':>7}"
    print(header)
    print("-" * len(header))
    keys = sorted(k for k in totals if k != "ALL") + ["ALL"]
    for key in keys:
        t = totals[key]
        pix_p, pix_r, pix_f1 = _prf1(t["pix_tp"], t["pix_fp"], t["pix_fn"])
        tok_p, tok_r, tok_f1 = _token_prf1(t)
        print(f"{key:<14}{int(t['n_images']):>6}{int(t['n_with_gt']):>6}  "
              f"{pix_p:>7.3f}{pix_r:>7.3f}{pix_f1:>7.3f}  "
              f"{tok_p:>7.3f}{tok_r:>7.3f}{tok_f1:>7.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True,
                    help="Path,Polygon CSV(s), comma-separated to combine")
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--no_rgb", action="store_true")
    ap.add_argument("--max_side", type=int, default=None)
    ap.add_argument("--ocr", default="auto", choices=["auto", "paddleocr", "easyocr"])
    # Threshold defaults are None: hard default < checkpoint profile < CLI
    # (same precedence as infer.py, via model.resolve_profile).
    ap.add_argument("--width_ths", type=float, default=None,
                    help="easyocr box-grouping tightness; must match infer.py "
                         "(see its help) for tuned thresholds to transfer")
    ap.add_argument("--no_char_split", dest="char_split", action="store_const",
                    const=False, default=None,
                    help="disable merged-box splitting; must match infer.py")
    ap.add_argument("--char_split", dest="char_split", action="store_const",
                    const=True, help=argparse.SUPPRESS)
    ap.add_argument("--ocr_cpu", action="store_true",
                    help="force EasyOCR onto CPU (default: auto-detect CUDA)")
    ap.add_argument("--overlap_thresh", type=float, default=0.15,
                    help="min fraction of a predicted box that must overlap "
                         "ground truth to count as a token-level hit")
    ap.add_argument("--token_thresh", type=float, default=None)
    ap.add_argument("--pixel_thresh", type=float, default=None)
    ap.add_argument("--min_frac_hot", type=float, default=None)
    ap.add_argument("--combined_thresh", type=float, default=None,
                    help="flag when mask_score + style_score (+ det_score) "
                         "reaches this - see attribute_mask_to_boxes")
    ap.add_argument("--no_style_check", dest="style_check", action="store_const",
                    const=False, default=None)
    ap.add_argument("--style_check", dest="style_check", action="store_const",
                    const=True, help=argparse.SUPPRESS)
    ap.add_argument("--detector", default=None,
                    help="optional YOLO weights fused as a third per-token "
                         "signal (must match infer.py --detector for tuned "
                         "thresholds to transfer)")
    ap.add_argument("--det_classes", default="fake")
    ap.add_argument("--det_conf", type=float, default=0.25)
    # None so the checkpoint profile can supply these (default < profile < CLI),
    # same as the other thresholds.
    ap.add_argument("--det_thresh", type=float, default=None)
    ap.add_argument("--det_overlap", type=float, default=None)
    ap.add_argument("--sweep", action="store_true",
                    help="grid-search token_thresh/min_frac_hot/"
                         "combined_thresh/style_check over the cached "
                         "predictions and print a ranked table")
    ap.add_argument("--save_profile", action="store_true",
                    help="embed the winning thresholds (--sweep) or this "
                         "run's resolved settings into the checkpoint, so "
                         "infer.py defaults to them")
    args = ap.parse_args()

    # Resolve the profile before the expensive collect (collect needs
    # width_ths/char_split, which may come from it). read_profile reads just the
    # threshold dict, without building the model and copying the ~100 MB of
    # weights collect_records loads again anyway.
    ckpt_profile = read_profile(args.weights)
    prof = resolve_profile(ckpt_profile,
                           token_thresh=args.token_thresh,
                           pixel_thresh=args.pixel_thresh,
                           min_frac_hot=args.min_frac_hot,
                           combined_thresh=args.combined_thresh,
                           style_check=args.style_check,
                           width_ths=args.width_ths,
                           char_split=args.char_split,
                           det_thresh=args.det_thresh,
                           det_overlap=args.det_overlap)
    if ckpt_profile:
        print(f"using checkpoint profile {ckpt_profile} "
              f"(CLI flags override) -> {prof}")

    records, _ = collect_records(
        args.csv, args.image_root, args.weights, backbone=args.backbone,
        include_rgb=not args.no_rgb, ocr_backend=args.ocr,
        max_side=args.max_side, width_ths=prof["width_ths"],
        char_split=prof["char_split"],
        ocr_gpu=False if args.ocr_cpu else None,
        detector=args.detector,
        det_classes=tuple(args.det_classes.split(",")),
        det_conf=args.det_conf)

    if args.sweep:
        base = dict(prof)  # carries det_thresh/det_overlap (resolved above)
        ranked = sweep(records, base, overlap_thresh=args.overlap_thresh)
        best = ranked[0][1]
        prof.update(best)
        print(f"\nbest combo -> {best}\nreport at the best combo:")

    totals = score_records(records, overlap_thresh=args.overlap_thresh,
                           token_thresh=prof["token_thresh"],
                           pixel_thresh=prof["pixel_thresh"],
                           min_frac_hot=prof["min_frac_hot"],
                           combined_thresh=prof["combined_thresh"],
                           style_check=prof["style_check"],
                           det_thresh=prof["det_thresh"],
                           det_overlap=prof["det_overlap"])
    _print_report(totals)

    if args.save_profile:
        save_profile_to_checkpoint(args.weights, prof)
        print(f"\nembedded profile into {args.weights}: {prof}")
        print("infer.py and evaluate.py now default to these thresholds for "
              "this checkpoint (CLI flags still override).")


def _selftest():
    """Scoring-semantics test (no model, no OCR, no files): the token-recall
    counter must credit a GT region once even when several flagged tokens cover
    it (the box-vs-region inflation _token_prf1 documents), while precision still
    counts each flagged box."""
    H, W = 100, 200

    def rect_mask(x0, y0, x1, y1):
        m = np.zeros((H, W), np.uint8)
        m[y0:y1, x0:x1] = 1
        return m

    # Record A: one GT region, two flagged tokens both landing on it.
    probA = np.zeros((H, W), np.float32)
    probA[20:40, 50:100] = 0.9
    polyA = rect_mask(50, 20, 100, 40)
    recA = {"doctype": "docA", "prob": probA.astype(np.float16),
            "gt_mask": polyA, "poly_masks": [polyA],
            "boxes": [(55, 22, 18, 16), (78, 22, 18, 16)],
            "texts": ["x", "y"], "style": None, "det_boxes": None}

    # Record B: one GT region the model misses, plus a flag on clean pixels.
    probB = np.zeros((H, W), np.float32)
    probB[10:25, 10:40] = 0.9              # hot, but away from the GT region
    polyB = rect_mask(120, 60, 170, 80)    # GT region, no prediction here
    recB = {"doctype": "docB", "prob": probB.astype(np.float16),
            "gt_mask": polyB, "poly_masks": [polyB],
            "boxes": [(12, 12, 26, 11)],   # sits on the hot clean area -> FP
            "texts": ["z"], "style": None, "det_boxes": None}

    t = score_records([recA, recB])["ALL"]
    assert t["tok_tp"] == 2, t["tok_tp"]                 # both A-tokens are hits
    assert t["tok_fp"] == 1, t["tok_fp"]                 # the B-token is an FP
    assert t["tok_region_tp"] == 1, t["tok_region_tp"]   # A's region found ONCE
    assert t["tok_fn"] == 1, t["tok_fn"]                 # B's region missed
    tok_p, tok_r, _ = _token_prf1(t)
    assert abs(tok_p - 2 / 3) < 1e-6 and abs(tok_r - 0.5) < 1e-6
    print("score_records token precision/recall semantics OK")

    # pixel counts: A predicts its region exactly (tp=area, fp=0); B predicts a
    # clean area (all fp) and misses its region (all fn).
    assert t["pix_fp"] > 0 and t["pix_fn"] > 0
    p, r, _ = _prf1(3, 1, 1)
    assert abs(p - 0.75) < 1e-6 and abs(r - 0.75) < 1e-6
    print("OK")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        _selftest()
