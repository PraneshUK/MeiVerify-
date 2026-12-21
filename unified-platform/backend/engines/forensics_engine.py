"""Document Forensics Engine combining DocAuth-master, Document-Tampering-Detection-main, and docverify-main."""

from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.utils import bgr_to_data_url, gray_to_heatmap_bgr, overlay_heatmap_bgr

# ---------------------------------------------------------------------------
# JPEG Annex-K standard luminance quantization table (Document-Tampering-Detection-main)
# ---------------------------------------------------------------------------
_STD_LUMA = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Fridrich SRM 3-kernel high-pass steganalysis bank (DocTampering & docverify)
# ---------------------------------------------------------------------------
_SRM_KERNELS = [
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    / 4.0,
    np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    )
    / 12.0,
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    / 2.0,
]

# Exact orthogonal low-pass decomposition filter coefficients for pure-NumPy 2D DWT fallback
_WAVELET_DEC_LO: Dict[str, np.ndarray] = {
    "haar": np.array([1 / math.sqrt(2), 1 / math.sqrt(2)], dtype=np.float64),
    "db1": np.array([1 / math.sqrt(2), 1 / math.sqrt(2)], dtype=np.float64),
    "db2": np.array([-0.12940952, 0.22414387, 0.83651630, 0.48296291], dtype=np.float64),
    "db4": np.array(
        [
            -0.01059740, 0.03288301, 0.03084138, -0.18703481,
            -0.02798377, 0.63088077, 0.71484657, 0.23037781,
        ],
        dtype=np.float64,
    ),
    "sym4": np.array(
        [
            -0.07576571, -0.02963553, 0.49761867, 0.80373875,
            0.29785780, -0.09921954, -0.01260397, 0.03222310,
        ],
        dtype=np.float64,
    ),
}


def _table_for_quality(q: int) -> np.ndarray:
    s = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    return np.clip(np.floor((_STD_LUMA * s + 50.0) / 100.0), 1.0, 255.0)


def estimate_jpeg_quality_from_bytes(raw_bytes: bytes) -> Optional[int]:
    """Estimate last-save JPEG quality from quantization tables."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            tables = getattr(im, "quantization", None)
        if not tables or 0 not in tables:
            return None
        luma = np.array(list(tables[0]), dtype=np.float64)
        if luma.size != 64:
            return None
        qs = np.arange(1, 101)
        dists = [float(np.abs(_table_for_quality(int(q)) - luma).mean()) for q in qs]
        return int(qs[int(np.argmin(dists))])
    except Exception:
        return None


def compute_blockiness(gray: np.ndarray) -> float:
    """8x8 JPEG grid strength via DFT amplitude at period 8 vs neighbor periods."""
    g = gray.astype(np.float32)
    ratios = []
    for axis in (0, 1):
        d = np.abs(np.diff(g, axis=axis)).mean(axis=1 - axis)
        d = d - d.mean()
        n = len(d)
        if n < 32:
            continue
        x = np.arange(n)

        def amp(period: float) -> float:
            return float(np.abs(np.sum(d * np.exp(-2j * np.pi * x / period))) / n)

        a8 = amp(8.0)
        bg = float(np.mean([amp(p) for p in (6.5, 7.0, 7.5, 8.5, 9.0, 9.5)]))
        ratios.append(a8 / max(bg, 1e-9))
    return float(np.mean(ratios)) if ratios else 0.0


def reencode_jpeg(image_bgr: np.ndarray, quality: int = 92) -> np.ndarray:
    """Re-encode at fixed JPEG quality to remove page-wide quality table confounds."""
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return image_bgr.copy()
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def compute_ela(image_bgr: np.ndarray, quality: int = 95, scale: float = 15.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute ELA color map (BGR uint8), normalized [0,1] scalar map, and intensity score."""
    q_safe = max(1, min(int(quality), 100))
    scale_safe = max(0.5, min(float(scale), 50.0))
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=q_safe)
    buf.seek(0)
    recompressed = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
    diff = np.abs(rgb.astype(np.float32) - recompressed)
    ela_rgb = np.clip(diff * scale_safe, 0.0, 255.0).astype(np.uint8)
    ela_bgr = cv2.cvtColor(ela_rgb, cv2.COLOR_RGB2BGR)
    scalar = np.clip(diff.max(axis=2) * (scale_safe / 255.0), 0.0, 1.0).astype(np.float32)
    score = float(ela_rgb.astype(np.float32).mean() / 255.0)
    return ela_bgr, scalar, round(score, 5)


def compute_srm_residuals(image_bgr: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Compute 3-channel Fridrich SRM high-pass steganalysis residuals."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    chans: List[np.ndarray] = []
    for k in _SRM_KERNELS:
        r = np.abs(cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=k))
        m = float(r.max())
        chans.append((r / m if m > 1e-6 else r).astype(np.float32))
    combined = np.mean(np.stack(chans, axis=2), axis=2).astype(np.float32)
    return combined, chans


def compute_edges(image_bgr: np.ndarray, blur_ksize: int = 3) -> Dict[str, np.ndarray]:
    """Compute Canny (Otsu-adaptive), Sobel, Laplacian, Prewitt X/Y edge maps."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    otsu_t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    canny = cv2.Canny(gray, max(10, int(otsu_t * 0.5)), max(30, int(otsu_t)))

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)

    lap = np.clip(np.abs(cv2.Laplacian(gray, cv2.CV_64F)), 0, 255).astype(np.uint8)

    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    ky = kx.T
    prewitt_x = np.clip(np.abs(cv2.filter2D(gray.astype(np.float32), -1, kx)), 0, 255).astype(np.uint8)
    prewitt_y = np.clip(np.abs(cv2.filter2D(gray.astype(np.float32), -1, ky)), 0, 255).astype(np.uint8)

    return {
        "canny": canny,
        "sobel": sobel,
        "laplacian": lap,
        "prewitt_x": prewitt_x,
        "prewitt_y": prewitt_y,
    }


def _dwt2_single(arr: np.ndarray, lo: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-level 2D separable orthogonal DWT with symmetric padding."""
    n = len(lo)
    hi = np.array([((-1) ** i) * lo[n - 1 - i] for i in range(n)], dtype=np.float64)
    # Convolve rows then downsample by 2
    pad = n - 1
    def _conv_rows(x: np.ndarray, filt: np.ndarray) -> np.ndarray:
        xp = np.pad(x, ((0, 0), (pad // 2, pad - pad // 2)), mode="reflect")
        out = np.zeros((x.shape[0], x.shape[1]), dtype=np.float64)
        for k in range(n):
            out += filt[k] * xp[:, k : k + x.shape[1]]
        return out[:, ::2]

    def _conv_cols(x: np.ndarray, filt: np.ndarray) -> np.ndarray:
        xp = np.pad(x, ((pad // 2, pad - pad // 2), (0, 0)), mode="reflect")
        out = np.zeros((x.shape[0], x.shape[1]), dtype=np.float64)
        for k in range(n):
            out += filt[k] * xp[k : k + x.shape[0], :]
        return out[::2, :]

    l_rows = _conv_rows(arr, lo)
    h_rows = _conv_rows(arr, hi)
    ll = _conv_cols(l_rows, lo)
    lh = _conv_cols(l_rows, hi)
    hl = _conv_cols(h_rows, lo)
    hh = _conv_cols(h_rows, hi)
    return ll, lh, hl, hh


def compute_wavelet(image_bgr: np.ndarray, wavelet: str = "db1", level: int = 3) -> Dict[str, Any]:
    """Multi-level 2D DWT high-frequency detail reconstruction + HH energy map."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    eff_wavelet = wavelet if wavelet in _WAVELET_DEC_LO else "db1"
    eff_level = max(1, min(int(level), 5))

    try:
        import pywt  # type: ignore

        max_lvl = max(1, min(eff_level, pywt.dwt_max_level(min(h, w), pywt.Wavelet(eff_wavelet).dec_len)))
        coeffs = pywt.wavedec2(gray, wavelet=eff_wavelet, level=max_lvl)
        lh1, hl1, hh1 = coeffs[-1]
        coeffs_hf = [np.zeros_like(coeffs[0])] + list(coeffs[1:])
        rec = np.abs(pywt.waverec2(coeffs_hf, wavelet=eff_wavelet))[:h, :w]
        engine_used = f"pywt/{eff_wavelet}"
    except Exception:
        lo = _WAVELET_DEC_LO.get(eff_wavelet, _WAVELET_DEC_LO["db1"])
        cur = gray.copy()
        details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for _ in range(eff_level):
            if min(cur.shape) < len(lo) * 2:
                break
            cur, lh, hl, hh = _dwt2_single(cur, lo)
            details.append((lh, hl, hh))
        hh1 = details[0][2] if details else np.zeros_like(gray)
        # Reconstruct weighted multi-scale high-frequency detail energy back to full size
        rec = np.zeros((h, w), dtype=np.float64)
        for idx, (lh, hl, hh) in enumerate(details):
            mag = np.sqrt(lh ** 2 + hl ** 2 + hh ** 2)
            up = cv2.resize(mag.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            rec += up / (2.0 ** idx)
        engine_used = f"numpy-dwt/{wavelet}"

    max_v = float(rec.max())
    norm = (rec / max_v) if max_v > 1e-8 else rec
    norm_f = np.clip(norm, 0.0, 1.0).astype(np.float32)
    heatmap_bgr = gray_to_heatmap_bgr(norm_f, colormap=cv2.COLORMAP_JET)

    hh_abs = np.abs(hh1).astype(np.float32)
    hh_norm = hh_abs / max(float(hh_abs.max()), 1e-6)
    hh_resized = cv2.resize(hh_norm, (w, h), interpolation=cv2.INTER_NEAREST)
    return {
        "norm_map": norm_f,
        "heatmap_bgr": heatmap_bgr,
        "hh_band_map": hh_resized,
        "hh_energy": round(float(np.mean(hh_abs)), 4),
        "hf_energy_mean": round(float(norm_f.mean()), 4),
        "engine": engine_used,
    }


def check_forensic_validity(raw_bytes: bytes, image_bgr: np.ndarray, ela_scalar: np.ndarray) -> Dict[str, Any]:
    """Run Document-Tampering-Detection-main ingest forensic gate on an uploaded image."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    is_jpeg = raw_bytes[:2] == b"\xff\xd8"
    q_est = estimate_jpeg_quality_from_bytes(raw_bytes) if is_jpeg else None
    blockiness = round(compute_blockiness(gray), 4)
    ela_mean = round(float(ela_scalar.mean()), 4)
    ela_p99 = round(float(np.percentile(ela_scalar, 99)), 4)

    reasons: List[str] = []
    hard = False

    if not is_jpeg:
        reasons.append("Input is non-JPEG (PNG/WebP/BMP) — original 8x8 JPEG quantization history is absent.")
    if (w == h or (w % 32 == 0 and h % 32 == 0)) and max(w, h) <= 768:
        reasons.append(f"Dimensions {w}x{h} match common ML batch-resize dimensions; original 8x8 grid may be resampled.")
        hard = True
    if q_est is not None and q_est < 78:
        reasons.append(f"Estimated last-save JPEG quality ~{q_est} (<78) — heavy recompression suppresses subtle ELA/SRM traces.")
    if ela_p99 < 0.04:
        reasons.append(f"Very low ELA dynamic range (p99={ela_p99:.3f}) — minimal differential compression signal.")

    if hard or (not is_jpeg and ela_p99 < 0.03):
        verdict = "VISUAL-ONLY"
    elif reasons:
        verdict = "LIMITED-JPEG"
    else:
        verdict = "FORENSIC-OK"

    return {
        "verdict": verdict,
        "is_jpeg": is_jpeg,
        "dimensions": [w, h],
        "quality_est": q_est,
        "blockiness": blockiness,
        "ela_mean": ela_mean,
        "ela_p99": ela_p99,
        "reasons": reasons,
    }


def _otsu_ink(gray_crop: np.ndarray) -> np.ndarray:
    if gray_crop.size == 0:
        return np.zeros_like(gray_crop, dtype=bool)
    _, bw = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw > 0


def _split_merged_box(gray: np.ndarray, box: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
    """Split multi-word line box at wide horizontal ink gaps (from Document-Tampering-Detection-main/attribution.py)."""
    x, y, bw, bh = box
    if bw < max(24, bh * 2):
        return [box]
    ink = _otsu_ink(gray[y : y + bh, x : x + bw])
    col_has_ink = ink.sum(axis=0) > max(1, int(0.05 * bh))
    gaps: List[Tuple[int, int, int]] = []
    i = 0
    while i < bw:
        if not col_has_ink[i]:
            j = i
            while j < bw and not col_has_ink[j]:
                j += 1
            if i > 0 and j < bw and (j - i) >= max(4, int(bh * 0.35)):
                gaps.append((j - i, i, j))
            i = j
        else:
            i += 1
    if not gaps:
        return [box]
    splits = sorted((g[1] + g[2]) // 2 for g in gaps)
    edges = [0] + splits + [bw]
    sub_boxes = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a >= 6:
            sub_boxes.append((x + a, y, b - a, bh))
    return sub_boxes or [box]


def analyze_text_style_attribution(
    image_bgr: np.ndarray,
    forensic_map: np.ndarray,
    max_tokens: int = 80,
) -> Dict[str, Any]:
    """Detect text regions and score ELA/SRM hotness + stroke-width/height style outliers."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Extract text line/word regions via adaptive Otsu ink + morphological horizontal grouping
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k_w = max(7, int(w * 0.012))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((2, k_w), np.uint8), iterations=1)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    raw_boxes: List[Tuple[int, int, int, int]] = []
    for i in range(1, n_cc):
        x, y, bw_i, bh_i, area = stats[i]
        if bh_i < 8 or bw_i < 8 or bh_i > int(h * 0.16) or bw_i > int(w * 0.85):
            continue
        if area < 30:
            continue
        raw_boxes.extend(_split_merged_box(gray, (int(x), int(y), int(bw_i), int(bh_i))))

    # Sort top-to-bottom, left-to-right and cap
    raw_boxes.sort(key=lambda b: (b[1] // 16, b[0]))
    raw_boxes = raw_boxes[:max_tokens]

    # Try optional EasyOCR text extraction if installed (non-blocking if absent)
    ocr_engine = "opencv-ink-morphology"
    ocr_text_preview = ""
    try:
        import easyocr  # type: ignore  # noqa: F401
        ocr_engine = "easyocr-available"
    except Exception:
        pass

    feats = []
    for bx, by, bw_i, bh_i in raw_boxes:
        ink = _otsu_ink(gray[by : by + bh_i, bx : bx + bw_i])
        stroke = 0.0
        if ink.sum() >= 6:
            dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
            vals = dist[ink]
            stroke = float(np.median(vals) * 2.0) if vals.size else 0.0
        f_patch = forensic_map[by : by + bh_i, bx : bx + bw_i]
        f_max = float(f_patch.max()) if f_patch.size else 0.0
        f_mean = float(f_patch.mean()) if f_patch.size else 0.0
        f_hot = float((f_patch >= 0.40).mean()) if f_patch.size else 0.0
        feats.append(
            {
                "box": [bx, by, bw_i, bh_i],
                "height": bh_i,
                "stroke": round(stroke, 2),
                "forensic_max": round(f_max, 3),
                "forensic_mean": round(f_mean, 3),
                "hot_frac": round(f_hot, 3),
            }
        )

    body_feats = [f for f in feats if f["box"][1] >= h * 0.10 and f["stroke"] > 0]
    body_heights = [f["height"] for f in body_feats]
    body_h = float(np.median(body_heights)) if body_heights else 0.0
    body_stroke = float(np.median([f["stroke"] for f in body_feats])) if body_feats else 0.0
    # Only apply typography style-outlier checks when image actually has uniform document-like text lines
    if len(body_heights) >= 8 and body_h > 0:
        q75, q25 = np.percentile(body_heights, [75, 25])
        is_doc_like = ((q75 - q25) / body_h) < 0.50
    else:
        is_doc_like = False

    overlay = image_bgr.copy()
    flagged: List[Dict[str, Any]] = []
    forensic_flagged_count = 0
    for f in feats:
        bx, by, bw_i, bh_i = f["box"]
        # Style outlier ratio against document body typography
        size_ratio = max(bh_i / max(body_h, 1.0), body_h / max(bh_i, 1.0)) if body_h > 0 else 1.0
        stroke_ratio = (
            max(f["stroke"] / max(body_stroke, 0.5), body_stroke / max(f["stroke"], 0.5))
            if (body_stroke > 0 and f["stroke"] > 0)
            else 1.0
        )
        style_flag = is_doc_like and (by >= h * 0.10) and (size_ratio >= 1.45 or stroke_ratio >= 1.50)
        forensic_flag = f["forensic_max"] >= 0.52 and f["hot_frac"] >= 0.12
        if forensic_flag:
            forensic_flagged_count += 1
        f["style_ratio"] = round(max(size_ratio, stroke_ratio), 2)
        f["flagged"] = bool(style_flag or forensic_flag)
        f["reason"] = (
            "forensic+style"
            if (forensic_flag and style_flag)
            else ("forensic-anomaly" if forensic_flag else ("style-outlier" if style_flag else "clean"))
        )

        if forensic_flag:
            color = (60, 60, 245)  # Red in BGR
        elif style_flag:
            color = (30, 165, 255)  # Orange in BGR
        else:
            color = (90, 200, 110)  # Green in BGR
        cv2.rectangle(overlay, (bx, by), (bx + bw_i, by + bh_i), color, 2 if f["flagged"] else 1)
        if f["flagged"]:
            flagged.append(f)

    return {
        "token_count": len(feats),
        "flagged_count": len(flagged),
        "forensic_flagged_count": forensic_flagged_count,
        "body_median_height_px": round(body_h, 1),
        "body_median_stroke_px": round(body_stroke, 2),
        "ocr_engine": ocr_engine,
        "ocr_text_preview": ocr_text_preview,
        "flagged_tokens": sorted(flagged, key=lambda x: x["forensic_max"], reverse=True)[:15],
        "overlay_url": bgr_to_data_url(overlay, max_dim=1100),
    }


def _compute_spatial_ela_anomaly(image_bgr: np.ndarray, ela_scalar: np.ndarray) -> Dict[str, float]:
    """Measure edge-normalized localized ELA contrast so uniform photos/PNGs don't false-positive."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx, gy) / 255.0

    h, w = ela_scalar.shape
    bh, bw = max(12, h // 20), max(12, w // 20)
    tiles_ela: List[float] = []
    tiles_edge: List[float] = []
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            tiles_ela.append(float(ela_scalar[y : y + bh, x : x + bw].mean()))
            tiles_edge.append(float(edge[y : y + bh, x : x + bw].mean()))

    if len(tiles_ela) < 4:
        return {"ela_z_p98": 0.0, "ela_z_max": 0.0, "ela_resid_max": 0.0}

    e_arr = np.array(tiles_ela, dtype=np.float32)
    g_arr = np.array(tiles_edge, dtype=np.float32)
    if float(g_arr.std()) > 1e-4:
        slope, intercept = np.polyfit(g_arr, e_arr, 1)
        slope = max(0.0, float(slope))
        resid = e_arr - (slope * g_arr + float(intercept))
    else:
        resid = e_arr - float(np.median(e_arr))

    med_r = float(np.median(resid))
    mad_r = float(np.median(np.abs(resid - med_r))) + 1e-4
    denom = 1.4826 * mad_r + 0.015
    z_max = (float(resid.max()) - med_r) / denom
    z_p98 = (float(np.percentile(resid, 98)) - med_r) / denom
    return {
        "ela_z_p98": round(max(0.0, z_p98), 2),
        "ela_z_max": round(max(0.0, z_max), 2),
        "ela_resid_max": round(max(0.0, float(resid.max())), 4),
    }


def run_full_forensics(
    raw_bytes: bytes,
    image_bgr: np.ndarray,
    ela_quality: int = 95,
    ela_scale: float = 15.0,
    wavelet_name: str = "db1",
    wavelet_level: int = 3,
    normalize_jpeg: bool = False,
) -> Dict[str, Any]:
    """Run complete multi-signal document forensics pipeline."""
    work_bgr = reencode_jpeg(image_bgr, quality=92) if normalize_jpeg else image_bgr

    ela_bgr, ela_scalar, ela_score = compute_ela(work_bgr, quality=ela_quality, scale=ela_scale)
    ela_overlay = overlay_heatmap_bgr(work_bgr, ela_scalar, alpha=0.45, colormap=cv2.COLORMAP_INFERNO)

    srm_combined, srm_chans = compute_srm_residuals(work_bgr)
    srm_heatmap = gray_to_heatmap_bgr(srm_combined, colormap=cv2.COLORMAP_VIRIDIS)

    edges = compute_edges(work_bgr)
    wave = compute_wavelet(work_bgr, wavelet=wavelet_name, level=wavelet_level)
    validity = check_forensic_validity(raw_bytes, image_bgr, ela_scalar)
    spatial = _compute_spatial_ela_anomaly(work_bgr, ela_scalar)

    # Combined forensic localization signal (60% ELA + 40% SRM)
    combined_map = np.clip(0.6 * ela_scalar + 0.4 * srm_combined, 0.0, 1.0).astype(np.float32)
    attribution = analyze_text_style_attribution(work_bgr, combined_map)

    # Compute localized tamper risk score [0, 100] from edge-normalized ELA outliers + forensic tokens
    ela_p95 = float(np.percentile(ela_scalar, 95))
    z_p98 = spatial["ela_z_p98"]
    rmax = spatial["ela_resid_max"]
    forensic_tokens = attribution["forensic_flagged_count"]
    token_ratio = forensic_tokens / max(1, attribution["token_count"])

    # Only count residual spikes that exceed normal JPEG edge-noise floor (rmax >= 0.015)
    z_signal = np.clip((z_p98 - 1.1) / 2.6, 0.0, 1.0) if rmax >= 0.015 else 0.0
    rmax_signal = np.clip((rmax - 0.012) / 0.11, 0.0, 1.0)
    tok_signal = np.clip(token_ratio * 3.0, 0.0, 1.0) if forensic_tokens >= 2 else 0.0

    raw_risk = 100.0 * min(1.0, 0.50 * z_signal + 0.30 * rmax_signal + 0.20 * tok_signal)
    risk_score = round(float(raw_risk), 1)

    if risk_score >= 60.0 or (z_p98 >= 3.0 and rmax >= 0.02):
        verdict = "Forged"
    elif risk_score >= 30.0 or (z_p98 >= 2.1 and rmax >= 0.015) or (forensic_tokens >= 3 and rmax >= 0.015):
        verdict = "Suspicious"
    else:
        verdict = "Authentic"

    return {
        "verdict": verdict,
        "risk_score": risk_score,
        "ela_score": ela_score,
        "ela_p95": round(ela_p95, 4),
        "ela_spatial_z": z_p98,
        "ela_resid_max": rmax,
        "srm_mean": round(float(srm_combined.mean()), 4),
        "wavelet_hf_energy": wave["hf_energy_mean"],
        "wavelet_engine": wave["engine"],
        "normalized_q92": normalize_jpeg,
        "validity_gate": validity,
        "attribution": attribution,
        "visuals": {
            "original": bgr_to_data_url(image_bgr, max_dim=1100),
            "ela": bgr_to_data_url(ela_bgr, max_dim=1100),
            "ela_overlay": bgr_to_data_url(ela_overlay, max_dim=1100),
            "srm_combined": bgr_to_data_url(srm_heatmap, max_dim=1100),
            "wavelet_heatmap": bgr_to_data_url(wave["heatmap_bgr"], max_dim=1100),
            "edge_canny": bgr_to_data_url(cv2.cvtColor(edges["canny"], cv2.COLOR_GRAY2BGR), max_dim=1100),
            "edge_sobel": bgr_to_data_url(cv2.cvtColor(edges["sobel"], cv2.COLOR_GRAY2BGR), max_dim=1100),
            "edge_laplacian": bgr_to_data_url(cv2.cvtColor(edges["laplacian"], cv2.COLOR_GRAY2BGR), max_dim=1100),
            "edge_prewitt_x": bgr_to_data_url(cv2.cvtColor(edges["prewitt_x"], cv2.COLOR_GRAY2BGR), max_dim=1100),
            "edge_prewitt_y": bgr_to_data_url(cv2.cvtColor(edges["prewitt_y"], cv2.COLOR_GRAY2BGR), max_dim=1100),
            "attribution_overlay": attribution["overlay_url"],
        },
    }
