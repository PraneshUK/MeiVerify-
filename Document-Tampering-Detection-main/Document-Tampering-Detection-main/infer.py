"""
End-to-end inference: JPEG -> forensic stack -> tampering mask -> tampered tokens.

Usage:
    python infer.py --image doc.jpg --weights checkpoints/tamper_seg_real_rerun.pth \
                    --out_dir results/

Model config and tuned thresholds come from the checkpoint itself (bundled
config + embedded profile); CLI flags override. Only old raw state-dict
checkpoints (tamper_seg_v3.pth and earlier) still need --backbone/--no_rgb.

Outputs, written to --out_dir:
    <name>_mask.png       the Stage-B tampering probability map
    <name>_overlay.png    original with tampered tokens boxed in red
    <name>_report.json    per-token boxes, scores, recognized text, flags

If no OCR backend is installed, pass --boxes_json with a list of [x,y,w,h]
boxes (e.g. exported from CRAFT) to still get token-level attribution.
"""

import argparse
import json
import os
from functools import lru_cache

import numpy as np
import cv2
import torch

from forensics import build_forensic_stack, reencode_jpeg
from model import load_inference_model, resolve_profile
from attribution import (attribute_mask_to_boxes, detect_and_split_tokens,
                         draw_results, unmatched_detections)


@lru_cache(maxsize=None)
def _yolo_model(weights_path):
    from ultralytics import YOLO  # optional dependency, loaded only if used
    return YOLO(weights_path)


def run_detector(image_bgr, weights_path, classes=("fake",), min_conf=0.25):
    """Run an external YOLO detector (e.g. the d1-trained fake/true field
    model) and return its kept detections as (x, y, w, h, conf).

    Only boxes whose class name is in `classes` count - d1's 'true' class
    marks genuine fields and must not add tamper evidence. The result feeds
    attribute_mask_to_boxes(det_boxes=...) as a third additive signal next to
    the forensic mask and the style check, which is what lets one inference
    call cover both forensically-alive inputs and recompressed VISUAL-ONLY
    ones (see check_forensic_validity.py).
    """
    model = _yolo_model(weights_path)
    out = []
    for res in model(image_bgr, verbose=False):
        names = res.names
        for b in res.boxes:
            conf = float(b.conf[0])
            if conf < min_conf or names[int(b.cls[0])] not in classes:
                continue
            x0, y0, x1, y1 = (float(v) for v in b.xyxy[0])
            out.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), conf))
    return out


def run_localizer(model, image_bgr, include_rgb, device, max_side=None,
                  srm_norm="per_image"):
    """Return a full-resolution (H, W) tampering probability map in [0, 1].

    ResNetUNet is fully convolutional, so - unlike training, which needs a
    fixed tile size to batch - inference can run the whole page at its native
    pixel resolution: no resize means no squashed aspect ratio and no
    character strokes blurred away before the network sees them (train.py's
    tiles are also native-resolution crops, so this matches the scale the
    model was actually trained at). max_side is an optional downscale cap,
    preserving aspect ratio, only for pages large enough to risk OOM.
    srm_norm must match the checkpoint's training value (load_inference_model
    returns it; older checkpoints default to "per_image").
    """
    h, w = image_bgr.shape[:2]
    image_bgr = reencode_jpeg(image_bgr)
    stack = build_forensic_stack(image_bgr, include_rgb=include_rgb,
                                 srm_norm=srm_norm)
    if max_side and max(h, w) > max_side:
        scale = max_side / max(h, w)
        stack = cv2.resize(stack, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(stack).permute(2, 0, 1).unsqueeze(0).float().to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    if prob.shape != (h, w):
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--max_side", type=int, default=None,
                    help="optional downscale cap (aspect-ratio preserved) for "
                         "very large scans; default runs at native resolution")
    ap.add_argument("--no_rgb", action="store_true")
    ap.add_argument("--ocr", default="auto",
                    choices=["auto", "paddleocr", "easyocr"])
    ap.add_argument("--ocr_cpu", action="store_true",
                    help="force EasyOCR onto CPU (default: auto-detect CUDA). "
                         "Use if OCR and the Stage-B net contend for VRAM on a "
                         "small GPU.")
    ap.add_argument("--width_ths", type=float, default=None,
                    help="easyocr box-grouping tightness; lower splits more "
                         "aggressively (default 0.2 vs easyocr's stock 0.5, "
                         "so a retyped value isn't merged with its label - "
                         "going all the way to word-level (0.0) was tested "
                         "and made things worse: it fragments the forensic "
                         "mask signal into noisier per-word false positives)")
    ap.add_argument("--boxes_json", default=None,
                    help="optional path to a JSON list of [x,y,w,h] boxes")
    # Threshold defaults are None so precedence is: hard default < profile
    # embedded in the checkpoint (evaluate.py --save_profile) < explicit CLI.
    ap.add_argument("--token_thresh", type=float, default=None)
    ap.add_argument("--pixel_thresh", type=float, default=None,
                    help="per-pixel probability to count as 'hot'")
    ap.add_argument("--min_frac_hot", type=float, default=None,
                    help="min fraction of hot pixels in a box to flag it")
    ap.add_argument("--combined_thresh", type=float, default=None,
                    help="flag a token when mask_score + style_score (+ "
                         "det_score) reaches this; lets weak signals combine "
                         "instead of requiring any one to independently clear "
                         "its own threshold (see attribute_mask_to_boxes)")
    ap.add_argument("--no_style_check", dest="style_check", action="store_const",
                    const=False, default=None,
                    help="disable the font size/weight outlier check (Stage C)")
    ap.add_argument("--style_check", dest="style_check", action="store_const",
                    const=True, help=argparse.SUPPRESS)  # override a profile's off
    ap.add_argument("--no_char_split", dest="char_split", action="store_const",
                    const=False, default=None,
                    help="disable splitting a merged multi-word OCR box (e.g. "
                         "a label glued to a retyped value) at its widest ink "
                         "gap - see attribution.split_merged_box")
    ap.add_argument("--char_split", dest="char_split", action="store_const",
                    const=True, help=argparse.SUPPRESS)  # override a profile's off
    ap.add_argument("--detector", default=None,
                    help="optional YOLO weights (e.g. the d1-trained fake/true "
                         "detector) fused as a third per-token signal - covers "
                         "recompressed inputs whose forensic history is gone")
    ap.add_argument("--det_classes", default="fake",
                    help="comma-separated detector class names that mean "
                         "'tampered' (others ignored)")
    ap.add_argument("--det_conf", type=float, default=0.25,
                    help="drop detections below this confidence")
    # None so the checkpoint profile can supply these (default < profile < CLI),
    # same as the other thresholds.
    ap.add_argument("--det_thresh", type=float, default=None,
                    help="detection confidence at which det_score reaches 1.0")
    ap.add_argument("--det_overlap", type=float, default=None,
                    help="min fraction of a token covered by a detection for "
                         "it to receive that detection's score")
    ap.add_argument("--flagged_only", action="store_true",
                    help="draw only flagged tokens on the overlay, omitting the "
                         "green clean-token boxes that clutter a dense page")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(args.image)
    name = os.path.splitext(os.path.basename(args.image))[0]

    # Stage B ---------------------------------------------------------------
    # New checkpoints carry backbone/in_channels/include_rgb (and possibly a
    # tuned threshold profile); legacy raw state_dicts fall back to the
    # --backbone / --no_rgb flags and the hard defaults.
    model, include_rgb, device, ckpt_profile, srm_norm = load_inference_model(
        args.weights, backbone=args.backbone, include_rgb=not args.no_rgb)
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
    prob = run_localizer(model, img, include_rgb, device, max_side=args.max_side,
                         srm_norm=srm_norm)

    cv2.imwrite(os.path.join(args.out_dir, f"{name}_mask.png"),
                (prob * 255).astype(np.uint8))

    # Stage C ---------------------------------------------------------------
    if args.boxes_json:
        with open(args.boxes_json) as f:
            boxes = [tuple(b) for b in json.load(f)]
        texts = [""] * len(boxes)
    else:
        boxes, texts = detect_and_split_tokens(img, backend=args.ocr,
                                               width_ths=prof["width_ths"],
                                               char_split=prof["char_split"],
                                               ocr_gpu=False if args.ocr_cpu else None)

    det_boxes = None
    if args.detector:
        det_boxes = run_detector(img, args.detector,
                                 classes=tuple(args.det_classes.split(",")),
                                 min_conf=args.det_conf)

    results = attribute_mask_to_boxes(prob, boxes, texts,
                                      token_thresh=prof["token_thresh"],
                                      pixel_thresh=prof["pixel_thresh"],
                                      min_frac_hot=prof["min_frac_hot"],
                                      combined_thresh=prof["combined_thresh"],
                                      image_bgr=img if prof["style_check"] else None,
                                      det_boxes=det_boxes,
                                      det_thresh=prof["det_thresh"],
                                      det_overlap=prof["det_overlap"])

    # Detections no flagged token carries (non-textual evidence: stamps,
    # signatures, photos) become region-level findings instead of vanishing
    # from a token-only report.
    det_regions = (unmatched_detections(det_boxes, results,
                                        det_overlap=prof["det_overlap"])
                   if det_boxes else [])

    overlay = draw_results(img, results, flagged_only=args.flagged_only,
                           det_regions=det_regions)
    cv2.imwrite(os.path.join(args.out_dir, f"{name}_overlay.png"), overlay)

    report = {
        "image": args.image,
        "num_tokens": len(results),
        "num_tampered": sum(r.tampered for r in results),
        "profile": prof,
        "detector": ({"weights": args.detector,
                      "num_detections": len(det_boxes),
                      "detections": [list(d) for d in det_boxes]}
                     if det_boxes is not None else None),
        "num_regions": len(det_regions),
        "regions": [{"box": [int(v) for v in d[:4]], "conf": round(float(d[4]), 3),
                     "source": "detector"} for d in det_regions],
        "tokens": [
            {"box": list(r.box), "text": r.text,
             "mean_prob": round(r.mean_prob, 4),
             "max_prob": round(r.max_prob, 4),
             "frac_hot": round(r.frac_hot, 4),
             "size_ratio": round(r.size_ratio, 3),
             "stroke_ratio": round(r.stroke_ratio, 3),
             "style_outlier": r.style_outlier,
             "mask_score": round(r.mask_score, 3),
             "style_score": round(r.style_score, 3),
             "det_score": round(r.det_score, 3),
             "combined_score": round(r.combined_score, 3),
             "tampered": r.tampered}
            for r in results
        ],
    }
    with open(os.path.join(args.out_dir, f"{name}_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"tampered tokens: {report['num_tampered']} / {report['num_tokens']}")
    for r in results:
        if r.tampered:
            print(f"  TAMPERED  box={r.box}  text={r.text!r}  "
                  f"combined={r.combined_score:.2f} (mask={r.mask_score:.2f} "
                  f"style={r.style_score:.2f} det={r.det_score:.2f})")
    for (x, y, w, h, conf) in det_regions:
        print(f"  REGION    box=({x}, {y}, {w}, {h})  conf={conf:.2f}  "
              f"(detector finding with no text token to carry it)")
    print(f"wrote mask / overlay / report to {args.out_dir}/")


if __name__ == "__main__":
    main()
