"""
Stage C - Character / word attribution: the piece Grad-CAM structurally cannot do.

Given (1) the original image and (2) a per-pixel tampering-probability mask from
Stage B, this module maps the mask onto individual text tokens (words / lines /
characters) and reports exactly which ones are tampered - with boxes, scores,
and (optionally) recognized text.

Text detection is pluggable:
  * If PaddleOCR / EasyOCR is installed, we use it to get boxes + text.
  * Otherwise you can pass boxes in directly (e.g. from CRAFT or your own OCR),
    so the module runs with zero heavy dependencies.

A box is flagged when the aggregated tampering probability inside it exceeds a
threshold. This turns a region blob into named tokens - "the exact line of words".
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple
import numpy as np
import cv2


@dataclass
class TokenResult:
    box: Tuple[int, int, int, int]   # x, y, w, h
    text: str
    mean_prob: float
    max_prob: float
    frac_hot: float                  # fraction of pixels above pixel_thresh
    tampered: bool
    style_outlier: bool = False      # flagged by font size/weight mismatch
    size_ratio: float = 1.0          # token height / document body-text height
    stroke_ratio: float = 1.0        # token stroke width / document body stroke
    mask_score: float = 0.0          # forensic-mask signal, 1.0 = at its own threshold
    style_score: float = 0.0         # typography signal, 1.0 = at its own threshold
    det_score: float = 0.0           # visual-detector signal, 1.0 = at its own threshold
    combined_score: float = 0.0      # mask_score + style_score + det_score


def _clip_box(box: Tuple[int, int, int, int], W: int, H: int):
    """Clamp an (x, y, w, h) box to image bounds; returns (x0, y0, x1, y1)."""
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    return x0, y0, x1, y1


def _otsu_ink(image_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Binary ink mask (255 = dark glyph pixels) of a crop, via Otsu."""
    gray = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


# ---------------------------------------------------------------------------
# Typography-consistency check (no forensic mask needed)
# ---------------------------------------------------------------------------
def _token_style_features(image_bgr: np.ndarray,
                          box: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """Return (height, stroke_width) estimated from the ink pixels in a box."""
    h = box[3]
    H, W = image_bgr.shape[:2]
    x0, y0, x1, y1 = _clip_box(box, W, H)
    if x1 <= x0 or y1 <= y0:
        return float(h), 0.0

    ink = _otsu_ink(image_bgr, x0, y0, x1, y1)
    if ink.mean() < 1.0:
        return float(h), 0.0

    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    stroke_width = float(dist[ink > 0].mean() * 2)
    return float(h), stroke_width


def style_outlier_scores(
    image_bgr: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    texts: Optional[List[str]] = None,
    max_len: int = 18,
    size_ratio_thresh: float = 1.25,
    stroke_ratio_thresh: float = 1.3,
    header_zone_frac: float = 0.10,
) -> List[dict]:
    """Flag tokens whose font size or stroke width doesn't match the
    document's dominant (body-text) style.

    Template-rendered documents (payslips, marksheets, certificates) are
    often tampered by retyping a field in a different size/weight than its
    neighbors - a value that's bigger or bolder than the rest of the table.
    That leaves little or no photographic/compression trace for ELA/SRM to
    find (there's no "pasted from elsewhere" JPEG history mismatch), but it's
    an obvious typographic outlier once you compare it to the page's
    dominant style. This is independent of - and complements - the
    forensic-mask signal in attribute_mask_to_boxes.

    header_zone_frac excludes the top of the page from flagging: letterheads
    / company logos are legitimately larger than body text by design, not a
    tamper signal, and sit almost exclusively in that band.

    Returns a continuous "style_score" (0 at the body-text norm, 1.0 at the
    size/stroke ratio threshold, growing beyond) alongside the boolean
    "style_outlier" flag (style_score >= 1.0), so a token can combine a weak
    style signal with a weak forensic-mask signal instead of needing either
    one to independently clear its own threshold - see attribute_mask_to_boxes.
    """
    texts = texts or [""] * len(boxes)
    H = image_bgr.shape[0]
    feats = [_token_style_features(image_bgr, b) for b in boxes]
    heights = np.array([f[0] for f in feats], dtype=np.float32)
    strokes = np.array([f[1] for f in feats], dtype=np.float32)

    body_h = float(np.median(heights)) if len(heights) else 0.0
    valid_strokes = strokes[strokes > 0]
    body_stroke = float(np.median(valid_strokes)) if len(valid_strokes) else 0.0

    out = []
    for (h, stroke), text, box in zip(feats, texts, boxes):
        size_ratio = h / body_h if body_h > 0 else 1.0
        stroke_ratio = stroke / body_stroke if body_stroke > 0 else 1.0
        is_short = len(text.strip()) <= max_len
        in_header_zone = box[1] < header_zone_frac * H

        size_score = max(0.0, (size_ratio - 1.0) / (size_ratio_thresh - 1.0))
        stroke_score = max(0.0, (stroke_ratio - 1.0) / (stroke_ratio_thresh - 1.0))
        style_score = max(size_score, stroke_score) if (is_short and not in_header_zone) else 0.0

        out.append({"size_ratio": size_ratio, "stroke_ratio": stroke_ratio,
                   "style_score": float(style_score),
                   "style_outlier": bool(style_score >= 1.0)})
    return out


# ---------------------------------------------------------------------------
# Core attribution logic (no OCR dependency)
# ---------------------------------------------------------------------------
def _detector_scores(boxes, det_boxes, det_thresh=0.5, det_overlap=0.30):
    """Per-token score from an external visual detector's (x, y, w, h, conf)
    "fake" detections: a token overlapped >= det_overlap of its area by a
    detection scores conf / det_thresh (1.0 = at threshold, unclamped - the
    same convention as mask_score, so the scores fuse additively)."""
    scores = []
    for (x, y, w, h) in (b[:4] for b in boxes):
        area = max(1, w * h)
        best = 0.0
        for db in det_boxes:
            dx, dy, dw, dh, conf = db[:5]
            ix = max(0, min(x + w, dx + dw) - max(x, dx))
            iy = max(0, min(y + h, dy + dh) - max(y, dy))
            if ix * iy / area >= det_overlap:
                best = max(best, float(conf) / det_thresh)
        scores.append(best)
    return scores


def attribute_mask_to_boxes(
    prob_mask: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    texts: Optional[List[str]] = None,
    pixel_thresh: float = 0.5,
    token_thresh: float = 0.30,
    min_frac_hot: float = 0.10,
    image_bgr: Optional[np.ndarray] = None,
    combined_thresh: float = 1.0,
    style_scores: Optional[List[dict]] = None,
    det_boxes: Optional[List[Tuple]] = None,
    det_thresh: float = 0.5,
    det_overlap: float = 0.30,
) -> List[TokenResult]:
    """Aggregate a probability mask within each text box and flag tampered ones.

    Args:
        prob_mask:   (H, W) float array in [0, 1], the Stage-B tampering map.
        boxes:       list of (x, y, w, h) text boxes (word/line/character).
        texts:       optional recognized text per box (same length as boxes).
        pixel_thresh: a pixel counts as "hot" above this probability.
        token_thresh: mask_score reaches 1.0 when the max in-box prob reaches
                     this (subject to min_frac_hot, see below). mask_score is
                     deliberately unclamped: a saturated mask hit can clear
                     combined_thresh on its own, without any style signal -
                     this is the behavior the combined_thresh=1.5 val sweep
                     was tuned on.
        min_frac_hot: mask_score is 0 unless at least this fraction of a
                     box's pixels are hot; this is a floor, not a ratio, since
                     a single fluke hot pixel shouldn't score anything.
        image_bgr:   optional original image; when given, a token also gets a
                     style_score (see style_outlier_scores) from font
                     size/weight, independent of the forensic mask.
        combined_thresh: flag a token when mask_score + style_score (+
                     det_score) reaches this. Each score alone reaching 1.0
                     reproduces the old either/or behavior, but a token can
                     also combine signals that are individually below their
                     own threshold (e.g. a font-size mismatch too subtle to
                     flag alone, on top of a faint forensic-mask hit) - see
                     the marksheet case in technical_plan.md, where the real
                     size difference was only ~15-20%, under
                     size_ratio_thresh on its own but part of a real tamper.
        style_scores: optionally precomputed style_outlier_scores() output for
                     these boxes; skips recomputing it (and needing image_bgr)
                     when scoring the same boxes repeatedly - evaluate.py's
                     threshold sweep.
        det_boxes:   optional (x, y, w, h, conf) "fake" detections from an
                     external visual detector (e.g. the d1-trained YOLO
                     model); adds a third additive det_score per token (see
                     _detector_scores). This is how the forensic pipeline and
                     the visual detector fuse into one report: forensics
                     carry recompressed-away cases nothing visual sees, the
                     detector carries images whose compression history is
                     gone (check_forensic_validity.py VISUAL-ONLY inputs).

    Returns:
        list of TokenResult, ranked by combined_score descending.
    """
    H, W = prob_mask.shape[:2]
    texts = texts or [""] * len(boxes)
    style = style_scores if style_scores is not None else (
        style_outlier_scores(image_bgr, boxes, texts)
        if image_bgr is not None else None)
    det = _detector_scores(boxes, det_boxes, det_thresh, det_overlap) \
        if det_boxes else None
    results: List[TokenResult] = []

    for i, (box, txt) in enumerate(zip(boxes, texts)):
        x0, y0, x1, y1 = _clip_box(box, W, H)
        if x1 <= x0 or y1 <= y0:
            continue
        region = prob_mask[y0:y1, x0:x1]
        mean_p = float(region.mean())
        max_p = float(region.max())
        frac_hot = float((region >= pixel_thresh).mean())
        mask_score = (max_p / token_thresh) if frac_hot >= min_frac_hot else 0.0

        s = style[i] if style is not None else None
        style_score = s["style_score"] if s else 0.0
        det_score = det[i] if det is not None else 0.0
        combined = mask_score + style_score + det_score
        tampered = combined >= combined_thresh

        results.append(TokenResult(
            (x0, y0, x1 - x0, y1 - y0), txt, mean_p, max_p, frac_hot, tampered,
            style_outlier=bool(s["style_outlier"]) if s else False,
            size_ratio=s["size_ratio"] if s else 1.0,
            stroke_ratio=s["stroke_ratio"] if s else 1.0,
            mask_score=mask_score, style_score=style_score,
            det_score=det_score, combined_score=combined))

    results.sort(key=lambda r: r.combined_score, reverse=True)
    return results


def unmatched_detections(det_boxes, results,
                         det_overlap: float = 0.30) -> List[Tuple]:
    """Detections whose evidence no flagged token carries - report these as
    region-level findings.

    Token attribution can only flag OCR-detected text, but a visual detector's
    'fake' box often covers non-textual evidence (a pasted stamp, signature,
    or photo - 38 of the 52 GT fake regions on the d1 test split contain no
    OCR-able text at all). A detection is "matched" when at least one flagged
    token is covered by it under the same criterion _detector_scores uses
    (intersection / token area >= det_overlap); everything else would silently
    vanish from a token-only report, so infer.py surfaces it separately.

    Returns the unmatched subset of det_boxes ((x, y, w, h, conf), strongest
    first).
    """
    flagged = [r.box for r in results if r.tampered]
    out = []
    for db in det_boxes:
        dx, dy, dw, dh, conf = db[:5]
        matched = False
        for (x, y, w, h) in flagged:
            ix = max(0, min(x + w, dx + dw) - max(x, dx))
            iy = max(0, min(y + h, dy + dh) - max(y, dy))
            if ix * iy / max(1, w * h) >= det_overlap:
                matched = True
                break
        if not matched:
            out.append(db)
    return sorted(out, key=lambda d: d[4], reverse=True)


def split_merged_box(
    image_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    text: str,
    min_ink_frac: float = 0.02,
    min_piece_px: int = 3,
) -> List[Tuple[int, int, int, int]]:
    """Split a box at its widest ink gaps when the OCR text looks like
    multiple merged fields (e.g. a label fused with a retyped value -
    "Net Payable: 173229", or "INI 173229" where the currency prefix is glued
    to the tampered digits).

    A standalone CRAFT model (per-character boxes) was tried for this and
    abandoned - the maintained package is years-stale and downgrades weight
    downloads to plain HTTP (see infer.py history). Full character-level
    splitting was also tried directly and made things worse: it fragments
    the forensic-mask signal into noisier per-character false positives.
    This takes the middle path: split only at as many gaps as there are
    whitespace-separated words in the recognized text (len(text.split()) - 1
    cuts, at the widest gaps in the box's column-wise ink profile), so a
    single-word box is never touched and a two-word merged box splits
    exactly once, at the space between the words - not at every letter.

    Returns [box] unchanged if the text is a single token or the crop is too
    small/blank to measure.
    """
    n_tokens = len(text.split())
    if n_tokens <= 1:
        return [box]

    H, W = image_bgr.shape[:2]
    x0, y0, x1, y1 = _clip_box(box, W, H)
    if x1 - x0 < 8 or y1 - y0 < 4:
        return [box]

    ink = _otsu_ink(image_bgr, x0, y0, x1, y1)
    if ink.mean() < 1.0:
        return [box]
    col_ink = (ink > 0).sum(axis=0).astype(np.float32) / ink.shape[0]

    gap_cols = np.where(col_ink <= min_ink_frac)[0]
    if len(gap_cols) == 0:
        return [box]

    # collapse consecutive gap columns into runs, keep interior ones only
    # (a gap touching either edge is margin, not an inter-word space)
    runs, start, prev = [], gap_cols[0], gap_cols[0]
    for c in gap_cols[1:]:
        if c - prev > 1:
            runs.append((start, prev))
            start = c
        prev = c
    runs.append((start, prev))
    bw = x1 - x0
    runs = [r for r in runs if r[0] > 1 and r[1] < bw - 2]
    if not runs:
        return [box]

    runs.sort(key=lambda r: r[1] - r[0], reverse=True)
    splits = sorted(runs[:n_tokens - 1], key=lambda r: r[0])
    cuts = [0] + [int((r[0] + r[1]) // 2) for r in splits] + [bw]

    sub_boxes = [(int(x0 + a), int(y0), int(b - a), int(y1 - y0))
                for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= min_piece_px]
    return sub_boxes if sub_boxes else [box]


# ---------------------------------------------------------------------------
# Optional OCR front-ends
# ---------------------------------------------------------------------------
def _cuda_available() -> bool:
    """True if a CUDA GPU is usable. torch is imported lazily so this module
    keeps its zero-heavy-dependency promise when boxes are passed in directly
    (no OCR, no torch needed)."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# Building an OCR reader loads its detection+recognition models from disk, which
# dominates per-image cost - many seconds each. Cache the reader so a
# multi-image run (evaluate.py, batch inference) pays that once, not per image.
@lru_cache(maxsize=None)
def _paddleocr_reader():
    from paddleocr import PaddleOCR  # optional dependency
    return PaddleOCR(use_angle_cls=False, show_log=False, lang="en")


@lru_cache(maxsize=None)
def _easyocr_reader(gpu: bool = False):
    import easyocr  # optional dependency
    return easyocr.Reader(["en"], gpu=gpu)


def detect_text_paddleocr(image_bgr: np.ndarray):
    """Return (boxes, texts) using PaddleOCR if available. Raises if not."""
    ocr = _paddleocr_reader()
    out = ocr.ocr(image_bgr, cls=False)
    boxes, texts = [], []
    for line in (out[0] or []):
        pts = np.array(line[0], dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        boxes.append((x, y, w, h))
        texts.append(line[1][0])
    return boxes, texts


def detect_text_easyocr(image_bgr: np.ndarray, width_ths: float = 0.2,
                        gpu: Optional[bool] = None):
    """Return (boxes, texts) using EasyOCR if available. Raises if not.

    EasyOCR's detector is CRAFT internally, but its default post-detection
    grouping (width_ths=0.5) merges separate fields on the same line into one
    box - e.g. a label and a retyped value ("Net Payable:" + "173229") end up
    in a single box, which dilutes any per-token forensic/style signal on the
    tampered part. Tightening width_ths keeps same-word characters grouped
    while splitting distinct fields, without needing a separate CRAFT model.

    gpu: run EasyOCR on CUDA (None = auto-detect). On CPU this is the pipeline's
    dominant per-image cost; on a small card it shares VRAM with the Stage-B
    segmentation net, so pass gpu=False if the two contend for memory.

    The reader is cached per gpu flag (see _easyocr_reader), so only width_ths -
    a per-call readtext() argument - varies between images; the models load once.
    """
    if gpu is None:
        gpu = _cuda_available()
    reader = _easyocr_reader(gpu=gpu)
    boxes, texts = [], []
    for pts, text, _conf in reader.readtext(image_bgr, width_ths=width_ths):
        pts = np.array(pts, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        boxes.append((x, y, w, h))
        texts.append(text)
    return boxes, texts


_announced_backend = None


def _announce_backend(backend: str):
    """Print the chosen OCR backend once per process. Which backend ran defines
    the token stream (and thus the boxes tuned thresholds were measured on), so
    a silent auto-mode switch is worth surfacing - but only once, not per image."""
    global _announced_backend
    if _announced_backend != backend:
        print(f"OCR backend: {backend}")
        _announced_backend = backend


def detect_text(image_bgr: np.ndarray, backend: str = "auto", **kwargs):
    """Try available OCR backends; return (boxes, texts). For character-level
    boxes, pass them directly to attribute_mask_to_boxes() instead of using
    this helper (e.g. via infer.py --boxes_json).

    In "auto" mode only a missing package (ImportError) falls through silently
    to the next backend. Any other failure is surfaced - a real PaddleOCR break
    (e.g. a removed constructor arg in a new version) must not silently switch
    the token stream out from under thresholds tuned on it."""
    if backend in ("auto", "paddleocr"):
        try:
            result = detect_text_paddleocr(image_bgr)
            _announce_backend("paddleocr")
            return result
        except ImportError:
            if backend == "paddleocr":
                raise
        except Exception as e:
            if backend == "paddleocr":
                raise
            print(f"WARNING: PaddleOCR failed ({type(e).__name__}: {e}); "
                  f"falling back to EasyOCR")
    if backend in ("auto", "easyocr"):
        try:
            result = detect_text_easyocr(image_bgr, **kwargs)
            _announce_backend("easyocr")
            return result
        except ImportError:
            if backend == "easyocr":
                raise
            # auto: nothing left to try -> the "no backend" message below.
            # A non-ImportError failure propagates (real breakage, not missing).
    raise RuntimeError(
        "No OCR backend available. Install paddleocr or easyocr, or pass boxes "
        "directly to attribute_mask_to_boxes().")


def detect_and_split_tokens(image_bgr: np.ndarray, backend: str = "auto",
                            width_ths: float = 0.2, char_split: bool = True,
                            ocr_gpu: Optional[bool] = None):
    """Full token-detection front-end: OCR, then split merged multi-word boxes.

    This is THE token pipeline - both infer.py and evaluate.py call it, so the
    thresholds tuned with evaluate.py are measured on exactly the token stream
    inference produces (they used to diverge: evaluate.py skipped the
    split_merged_box pass and easyocr's width_ths, silently tuning on
    different boxes than production flagged).

    ocr_gpu is passed through to the EasyOCR backend (None = auto-detect CUDA).

    Returns (boxes, texts). When a merged box splits into exactly as many
    pieces as the recognized text has words, each piece keeps its word;
    otherwise piece texts are left empty rather than misassigned.
    """
    boxes, texts = detect_text(image_bgr, backend=backend, width_ths=width_ths,
                               gpu=ocr_gpu)
    if not char_split:
        return boxes, texts
    out_boxes, out_texts = [], []
    for b, t in zip(boxes, texts):
        pieces = split_merged_box(image_bgr, b, t)
        words = t.split()
        if len(pieces) == len(words):
            piece_texts = words
        elif len(pieces) == 1:
            piece_texts = [t]
        else:
            piece_texts = [""] * len(pieces)
        out_boxes.extend(pieces)
        out_texts.extend(piece_texts)
    return out_boxes, out_texts


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def draw_results(image_bgr: np.ndarray, results: List[TokenResult],
                 flagged_only: bool = False,
                 det_regions: Optional[List[Tuple]] = None) -> np.ndarray:
    """Draw green boxes on clean tokens, red on forensic-mask hits, orange on
    style-led outliers (font size/weight mismatch), blue on visual-detector-led
    hits (external YOLO 'fake' detection carrying the flag).

    det_regions: optional (x, y, w, h, conf) detector findings not carried by
    any flagged token (see unmatched_detections) - drawn as thick blue boxes
    labeled "region", since they mark non-textual evidence (stamps,
    signatures) rather than a specific token.

    flagged_only: skip the green clean-token boxes and draw only the flagged
    ones. On a dense page - a payslip or marksheet with hundreds of tokens -
    the clean boxes otherwise bury the handful of real hits.
    """
    out = image_bgr.copy()
    for (x, y, w, h, conf) in (det_regions or []):
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)),
                      (255, 100, 0), 3)
        cv2.putText(out, f"region {conf:.2f}", (int(x), max(0, int(y) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 1, cv2.LINE_AA)
    for r in results:
        if flagged_only and not r.tampered:
            continue
        x, y, w, h = r.box
        if r.tampered and r.det_score > max(r.mask_score, r.style_score):
            color = (255, 100, 0)   # blue: visual-detector-led catch
        elif r.tampered and r.style_score > r.mask_score:
            color = (0, 140, 255)   # orange: style-led catch
        elif r.tampered:
            color = (0, 0, 255)     # red: forensic-mask-led catch
        else:
            color = (0, 180, 0)
        thick = 2 if r.tampered else 1
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thick)
        if r.tampered:
            label = f"{r.combined_score:.2f}" + (" style" if r.style_outlier else "")
            cv2.putText(out, label, (x, max(0, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    # Self-test with a synthetic mask + hand-specified boxes (no OCR needed).
    H, W = 200, 400
    prob = np.zeros((H, W), np.float32)
    prob[40:70, 120:190] = 0.9          # a "tampered" hotspot
    boxes = [(20, 40, 60, 30),          # clean word
             (120, 40, 70, 30),         # overlaps the hotspot -> tampered
             (250, 40, 80, 30)]         # clean word
    texts = ["Name:", "8 7", "Grade"]
    results = attribute_mask_to_boxes(prob, boxes, texts)
    for r in results:
        flag = "TAMPERED" if r.tampered else "ok"
        print(f"{r.text!r:10} mean={r.mean_prob:.2f} max={r.max_prob:.2f} "
              f"hot={r.frac_hot:.2f} -> {flag}")
    assert any(r.tampered and r.text == "8 7" for r in results)

    # Style-outlier path: no forensic mask signal at all (prob_mask all zero),
    # but one box has a much bigger/bolder font than its neighbors.
    page = np.full((120, 400, 3), 255, np.uint8)
    cv2.putText(page, "84", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(page, "95", (150, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(page, "67", (320, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    flat_prob = np.zeros((120, 400), np.float32)
    style_boxes = [(25, 35, 35, 30), (145, 30, 60, 45), (315, 35, 35, 30)]
    style_texts = ["84", "95", "67"]
    style_results = attribute_mask_to_boxes(flat_prob, style_boxes, style_texts,
                                            image_bgr=page)
    for r in style_results:
        print(f"{r.text!r:6} size_ratio={r.size_ratio:.2f} "
              f"stroke_ratio={r.stroke_ratio:.2f} style_outlier={r.style_outlier}")
    assert any(r.tampered and r.style_outlier and r.text == "95" for r in style_results)

    # detector fusion: with a flat forensic mask and no style signal, a token
    # covered by a confident external 'fake' detection must still be flagged,
    # and a token outside every detection must not be.
    det_prob = np.zeros((H, W), np.float32)
    det_results = attribute_mask_to_boxes(
        det_prob, boxes, texts, combined_thresh=1.5,
        det_boxes=[(110, 30, 100, 50, 0.85)])  # covers the middle box only
    by_text = {r.text: r for r in det_results}
    assert by_text["8 7"].tampered and by_text["8 7"].det_score > 1.0
    assert not by_text["Name:"].tampered and by_text["Name:"].det_score == 0.0
    # precomputed style_scores must be honored without image_bgr
    pre = [{"style_score": 2.0, "style_outlier": True,
            "size_ratio": 2.0, "stroke_ratio": 1.0}] + \
          [{"style_score": 0.0, "style_outlier": False,
            "size_ratio": 1.0, "stroke_ratio": 1.0}] * 2
    pre_results = attribute_mask_to_boxes(det_prob, boxes, texts,
                                          combined_thresh=1.5, style_scores=pre)
    assert any(r.tampered and r.text == "Name:" for r in pre_results)
    print("detector fusion + precomputed style OK")

    # unmatched_detections: the detection that flagged a token is "carried";
    # a detection over empty page (no OCR token, e.g. a pasted stamp) is not,
    # and must surface as a region-level finding.
    dets = [(110, 30, 100, 50, 0.85),   # covers the flagged middle token
            (300, 120, 60, 60, 0.90)]   # covers no token at all
    regions = unmatched_detections(dets, det_results)
    assert regions == [(300, 120, 60, 60, 0.90)], regions
    print("unmatched_detections OK")

    # split_merged_box: a two-word merged OCR box ("label" + "value") must
    # split once, at the space, not at every letter.
    merged_page = np.full((60, 300, 3), 255, np.uint8)
    cv2.putText(merged_page, "INI 173229", (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 0, 0), 2, cv2.LINE_AA)
    merged_box = (5, 15, 220, 35)
    pieces = split_merged_box(merged_page, merged_box, "INI 173229")
    assert len(pieces) == 2, f"expected a single split into 2 pieces, got {len(pieces)}"
    single_word = split_merged_box(merged_page, merged_box, "173229")
    assert single_word == [merged_box], "single-token boxes must not be split"
    print(f"split_merged_box('INI 173229') -> {pieces}")
    print("OK")
