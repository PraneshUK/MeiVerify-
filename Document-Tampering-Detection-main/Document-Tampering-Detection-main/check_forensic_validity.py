"""
Ingest gate: does a dataset still carry the forensic signal Stage B needs?

Stage B learns from ELA / SRM traces of the *original* compression history.
A dataset that was batch-resized or re-encoded after tampering (Roboflow
exports do both) loses that history: training runs fine and silently learns
nothing - exactly what happened with the d1 certificate set, which had to be
routed to a plain visual detector instead. This script scores a sample of
images and reports a verdict BEFORE a training run is wasted:

  FORENSIC-OK   train Stage B (train.py) on it.
  SUSPECT       some warnings; spot-check before trusting a Stage-B run.
  VISUAL-ONLY   compression history is gone; train a visual detector
                (see make_forgery_detector_splits.py + ultralytics) instead.

Signals (all heuristics - a gate, not a proof):
  * format          non-JPEG files (PNG/WebP) have no JPEG history at all.
  * uniform dims    every image sharing one exact size - especially a square
                    or multiple-of-32 size like 640x640 - is the signature of
                    a batch resize by an ML-export tool, which destroys the
                    original 8x8 compression grid.
  * quality_est     last-save JPEG quality, estimated from the file's
                    quantization tables. Very low (<78, see assess() for the
                    calibration) means the last save already crushed the
                    subtle history ELA reads.
  * blockiness      strength of the exactly-period-8 JPEG grid in pixel
                    gradients (DFT amplitude at period 8 over nearby periods).
                    Diagnostic only - it reliably drops when the SAME content
                    is resampled (validated in the self-test), but its
                    absolute value varies too much across content to gate on
                    (the known-good real training set measures ~0.45 while a
                    fresh synthetic q80 page measures ~0.86).
  * ela_mean/p99    dynamic range of the ELA map at the project's settings;
                    near-zero everywhere means little for the model to read.

Usage:
    python check_forensic_validity.py --images "Data/second dataset d1Certificate forgery detection/train/images" --sample 30
    python check_forensic_validity.py --csv Data/train/train_real.csv --image_root Data/train
"""

import argparse
import glob
import os

import cv2
import numpy as np

from forensics import error_level_analysis

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
JPEG_EXTS = (".jpg", ".jpeg")

# JPEG spec (Annex K) luminance quantization table, for quality estimation.
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def _table_for_quality(q):
    s = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    return np.clip(np.floor((_STD_LUMA * s + 50) / 100), 1, 255)


def estimate_jpeg_quality(path):
    """Estimate the last-save quality of a JPEG from its quantization tables.
    Returns None for non-JPEGs or unreadable tables."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            tables = getattr(im, "quantization", None)
        if not tables:
            return None
        luma = np.array(list(tables[0]), dtype=np.float64)
        qs = np.arange(1, 101)
        dists = [np.abs(_table_for_quality(q) - luma).mean() for q in qs]
        return int(qs[int(np.argmin(dists))])
    except Exception:
        return None


def blockiness(gray):
    """8x8 JPEG grid strength: DFT amplitude of the gradient profile at
    exactly period 8, over the mean amplitude at nearby non-grid periods.
    A resize moves the grid off period 8, so this drops on resampled copies
    of the same content. Comparable within one dataset/content only - see
    module docstring for why it is a diagnostic, not a gate."""
    g = gray.astype(np.float32)
    ratios = []
    for axis in (0, 1):
        d = np.abs(np.diff(g, axis=axis)).mean(axis=1 - axis)  # per-line profile
        d = d - d.mean()
        n = len(d)
        if n < 32:
            continue
        x = np.arange(n)

        def amp(period):
            return np.abs(np.sum(d * np.exp(-2j * np.pi * x / period))) / n

        a8 = amp(8.0)
        bg = np.mean([amp(p) for p in (6.5, 7.0, 7.5, 8.5, 9.0, 9.5)])
        ratios.append(a8 / max(bg, 1e-9))
    return float(np.mean(ratios)) if ratios else 0.0


def score_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ela = error_level_analysis(img)
    ext = os.path.splitext(path)[1].lower()
    return {
        "path": path,
        "is_jpeg": ext in JPEG_EXTS,
        "size": (img.shape[1], img.shape[0]),  # (W, H)
        "quality_est": estimate_jpeg_quality(path) if ext in JPEG_EXTS else None,
        "blockiness": round(blockiness(gray), 4),
        "ela_mean": round(float(ela.mean()), 4),
        "ela_p99": round(float(np.percentile(ela, 99)), 4),
    }


def _looks_batch_resized(sizes):
    """True when every sampled image has the same dimensions and that size
    looks machine-chosen (square, or both sides multiples of 32) - scanned or
    rendered documents vary in size; a fixed 640x640 does not happen naturally."""
    uniq = set(sizes)
    if len(uniq) != 1 or len(sizes) < 3:
        return False
    w, h = next(iter(uniq))
    return w == h or (w % 32 == 0 and h % 32 == 0)


def assess(records, low_quality=78):
    """Turn per-image records into (verdict, reasons).

    Only format, uniform machine dimensions, and last-save quality gate the
    verdict; blockiness is reported but not gated on (see module docstring).

    low_quality=78 is calibrated on this project's data: the real training
    set measures median q~80 (range 70-85) and demonstrably trains to pixel
    F1 0.918, so ~80 must pass; the destroyed d1 Roboflow export measures
    q75, so 75 should warn even without its uniform-dimension giveaway.
    """
    reasons = []
    hard = False

    n = len(records)
    n_nonjpeg = sum(1 for r in records if not r["is_jpeg"])
    if n_nonjpeg:
        reasons.append(f"{n_nonjpeg}/{n} images are not JPEG - no JPEG "
                       f"compression history for ELA to read")
        if n_nonjpeg > n // 2:
            hard = True

    if _looks_batch_resized([r["size"] for r in records]):
        w, h = records[0]["size"]
        reasons.append(f"all sampled images are exactly {w}x{h} - a batch "
                       f"resize signature (ML-export tools); the original "
                       f"compression grid is destroyed by resizing")
        hard = True

    qs = [r["quality_est"] for r in records if r["quality_est"]]
    if qs and float(np.median(qs)) < low_quality:
        reasons.append(f"median last-save quality ~{int(np.median(qs))} "
                       f"(<{low_quality}) - aggressive recompression crushes "
                       f"the subtle history differences ELA/SRM read")

    if hard:
        return "VISUAL-ONLY", reasons
    if reasons:
        return "SUSPECT", reasons
    return "FORENSIC-OK", reasons


def gather_paths(args):
    if args.images:
        paths = sorted(p for p in glob.glob(os.path.join(args.images, "*"))
                       if p.lower().endswith(IMG_EXTS))
    else:
        import pandas as pd
        df = pd.concat([pd.read_csv(p) for p in args.csv.split(",")],
                       ignore_index=True)
        paths = [os.path.join(args.image_root, str(p)) for p in df["Path"]]
    if not paths:
        raise SystemExit("no images found")
    if args.sample and len(paths) > args.sample:
        rng = np.random.default_rng(args.seed)
        paths = [paths[i] for i in
                 sorted(rng.choice(len(paths), args.sample, replace=False))]
    return paths


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="directory of images to check")
    src.add_argument("--csv", help="Path,Polygon CSV(s), comma-separated")
    ap.add_argument("--image_root", default=".",
                    help="root the CSV Path column is relative to")
    ap.add_argument("--sample", type=int, default=30,
                    help="max images to score (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", action="store_true",
                    help="print per-image metrics, not just the summary")
    args = ap.parse_args()

    paths = gather_paths(args)
    records = [r for r in (score_image(p) for p in paths) if r is not None]
    if not records:
        raise SystemExit("no readable images")

    if args.verbose:
        for r in records:
            print(f"{os.path.basename(r['path']):<50} {r['size'][0]}x{r['size'][1]:<6}"
                  f" jpeg={r['is_jpeg']} q~{r['quality_est']} "
                  f"block={r['blockiness']:.3f} ela_p99={r['ela_p99']:.3f}")
        print()

    qs = [r["quality_est"] for r in records if r["quality_est"]]
    blocks = [r["blockiness"] for r in records if r["is_jpeg"]]
    print(f"scored {len(records)} images "
          f"({sum(r['is_jpeg'] for r in records)} JPEG)")
    if qs:
        print(f"  last-save quality: median ~{int(np.median(qs))} "
              f"(range {min(qs)}-{max(qs)})")
    if blocks:
        print(f"  8x8-grid blockiness: median {float(np.median(blocks)):.3f}")
    print(f"  ELA p99: median {float(np.median([r['ela_p99'] for r in records])):.3f}")
    print(f"  unique dimensions: {len(set(r['size'] for r in records))}")

    verdict, reasons = assess(records)
    print(f"\nverdict: {verdict}")
    for reason in reasons:
        print(f"  - {reason}")
    if verdict == "VISUAL-ONLY":
        print("\n  -> do NOT train Stage B on this data; use the visual "
              "detector path (make_forgery_detector_splits.py + a YOLO "
              "model), or source the original pre-export images.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        # Self-test: synthetic checks of each signal (no external files).
        import tempfile

        rng = np.random.default_rng(0)
        page = np.full((480, 640, 3), 235, np.uint8)
        page += rng.integers(0, 12, page.shape).astype(np.uint8)
        for i in range(12):  # text-like dark rows so gradients aren't flat
            cv2.putText(page, "Certificate 1234", (20, 35 + i * 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)

        with tempfile.TemporaryDirectory() as td:
            jp = os.path.join(td, "doc.jpg")
            cv2.imwrite(jp, page, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            r = score_image(jp)
            assert r["is_jpeg"] and r["quality_est"] is not None
            assert abs(r["quality_est"] - 80) <= 4, \
                f"q estimate {r['quality_est']} too far from 80"

            # resampling after the save must reduce the period-8 grid
            # strength on the same content (the property that makes
            # blockiness a useful diagnostic)
            saved = cv2.imread(jp)
            resized = cv2.resize(saved, None, fx=0.71, fy=0.71,
                                 interpolation=cv2.INTER_LINEAR)
            b_orig = blockiness(cv2.cvtColor(saved, cv2.COLOR_BGR2GRAY))
            b_res = blockiness(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))
            assert b_orig > b_res, f"grid must weaken after resize ({b_orig:.3f} vs {b_res:.3f})"

        # verdict logic: uniform machine-round dims -> VISUAL-ONLY
        fake = [{"path": f"x{i}.jpg", "is_jpeg": True, "size": (640, 640),
                 "quality_est": 90, "blockiness": 1.1,
                 "ela_mean": 0.05, "ela_p99": 0.3} for i in range(5)]
        v, why = assess(fake)
        assert v == "VISUAL-ONLY", (v, why)
        varied = [dict(f, size=(600 + 7 * i, 820 + 3 * i)) for i, f in enumerate(fake)]
        v2, _ = assess(varied)
        assert v2 == "FORENSIC-OK", v2
        print("quality estimate, blockiness, verdict logic OK")
        print("OK")
