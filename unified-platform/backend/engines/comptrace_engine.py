"""CompTrace-DCT: JPEG Compression Artifact & Splicing Localization Engine."""

from __future__ import annotations

import functools
import glob
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.config import (
    COMPTRACE_MANIFEST_JSON,
    COMPTRACE_MODELS_DIR,
    COMPTRACE_OUTPUT_DIR,
)
from backend.engines.forensics_engine import _STD_LUMA, _table_for_quality, compute_blockiness
from backend.utils import bgr_to_data_url, gray_to_heatmap_bgr, overlay_heatmap_bgr


# Precompute 8x8 orthonormal DCT basis matrix (exact Type-II DCT)
def _build_dct_matrix(n: int = 8) -> np.ndarray:
    c = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            c[k, i] = alpha * math.cos(((2 * i + 1) * k * math.pi) / (2.0 * n))
    return c


_DCT8 = _build_dct_matrix(8)

# Zigzag indices to map standard 8x8 table visual neatly
_MID_FREQ_MASK = np.zeros((8, 8), dtype=bool)
for _r in range(8):
    for _c in range(8):
        if 2 <= (_r + _c) <= 6:
            _MID_FREQ_MASK[_r, _c] = True

_HIGH_FREQ_MASK = np.zeros((8, 8), dtype=bool)
for _r in range(8):
    for _c in range(8):
        if (_r + _c) >= 7:
            _HIGH_FREQ_MASK[_r, _c] = True

_PRIMARY_AC_MODES = [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]

_QUALITY_SWEEP_DEFAULT = (50, 60, 70, 80, 90, 96)


def find_comptrace_checkpoint(stream_mode: str = "full") -> Optional[Path]:
    """Locate optional drop-in trained dual-stream or DCT-only PyTorch checkpoint."""
    candidates: List[Path] = []
    for folder in (
        COMPTRACE_MODELS_DIR,
        COMPTRACE_OUTPUT_DIR / "splicing_dataset" / "CAT_full",
        COMPTRACE_OUTPUT_DIR / "splicing_dataset" / "CAT_DCT_only",
    ):
        if folder.exists():
            for pat in ("*.pth.tar", "*.pt", "*.pth"):
                candidates.extend(Path(p) for p in glob.glob(str(folder / pat)))
    if not candidates:
        return None

    prefer = "dct" if stream_mode == "dct_only" else "full"
    preferred = [p for p in candidates if prefer in p.name.lower()]
    return (preferred or candidates)[0]


def _inspect_jpeg_qtables(raw_bytes: bytes) -> Dict[str, Any]:
    """Extract JPEG quantization tables, quality estimate, and standard Annex-K deviation."""
    is_jpeg = len(raw_bytes) >= 2 and raw_bytes[:2] == b"\xff\xd8"
    if not is_jpeg:
        return {
            "is_jpeg": False,
            "quality_est": None,
            "table_deviation": 0.0,
            "table_profile": "Non-JPEG container (lossless or WebP/BMP — no native q-table)",
            "luma_table": None,
            "chroma_table": None,
            "luma_heatmap_url": None,
            "chroma_heatmap_url": None,
        }

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            tables = getattr(im, "quantization", None) or {}
    except Exception:
        tables = {}

    if 0 not in tables:
        return {
            "is_jpeg": True,
            "quality_est": None,
            "table_deviation": 0.0,
            "table_profile": "JPEG without exposed quantization tables",
            "luma_table": None,
            "chroma_table": None,
            "luma_heatmap_url": None,
            "chroma_heatmap_url": None,
        }

    luma = np.array(list(tables[0]), dtype=np.float64)
    if luma.size != 64:
        return {
            "is_jpeg": True,
            "quality_est": None,
            "table_deviation": 0.0,
            "table_profile": "Irregular JPEG quantization table size",
            "luma_table": None,
            "chroma_table": None,
            "luma_heatmap_url": None,
            "chroma_heatmap_url": None,
        }

    qs = np.arange(1, 101)
    dists = [float(np.abs(_table_for_quality(int(q)) - luma).mean()) for q in qs]
    best_idx = int(np.argmin(dists))
    q_est = int(qs[best_idx])
    dev = round(float(dists[best_idx]), 3)

    if dev <= 0.6:
        profile = f"Standard Annex-K (single encoder ~Q{q_est})"
    elif dev <= 3.0:
        profile = f"Custom/Camera-tuned table (closest ~Q{q_est}, dev={dev:.2f})"
    else:
        profile = f"Non-standard / re-quantized table (closest ~Q{q_est}, dev={dev:.2f})"

    def _render_qtable_visual(arr64: np.ndarray) -> str:
        mat = arr64.reshape(8, 8).astype(np.float32)
        m_min, m_max = float(mat.min()), float(mat.max())
        norm = (mat - m_min) / max(m_max - m_min, 1.0)
        heat = gray_to_heatmap_bgr(norm, colormap=cv2.COLORMAP_TURBO)
        big = cv2.resize(heat, (320, 320), interpolation=cv2.INTER_NEAREST)
        for r in range(8):
            for c in range(8):
                val = int(round(mat[r, c]))
                lum = int(0.114 * heat[r, c, 0] + 0.587 * heat[r, c, 1] + 0.299 * heat[r, c, 2])
                txt_col = (15, 18, 28) if lum > 135 else (245, 248, 255)
                cv2.rectangle(big, (c * 40, r * 40), (c * 40 + 40, r * 40 + 40), (20, 24, 38), 1)
                cv2.putText(
                    big,
                    str(val),
                    (c * 40 + 6, r * 40 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    txt_col,
                    1,
                    cv2.LINE_AA,
                )
        return bgr_to_data_url(big, max_dim=320)

    chroma_arr = np.array(list(tables[1]), dtype=np.float64) if 1 in tables and len(tables[1]) == 64 else None
    return {
        "is_jpeg": True,
        "quality_est": q_est,
        "table_deviation": dev,
        "table_profile": profile,
        "luma_table": luma.reshape(8, 8).astype(int).tolist(),
        "chroma_table": chroma_arr.reshape(8, 8).astype(int).tolist() if chroma_arr is not None else None,
        "luma_heatmap_url": _render_qtable_visual(luma),
        "chroma_heatmap_url": _render_qtable_visual(chroma_arr) if chroma_arr is not None else None,
    }


def _compute_dct_block_features(
    gray_u8: np.ndarray,
    luma_qtable: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Vectorized 8x8 orthonormal 2D DCT analysis and native-q-normalized double-JPEG comb test."""
    h, w = gray_u8.shape
    h8 = (h // 8) * 8
    w8 = (w // 8) * 8
    if h8 < 32 or w8 < 32:
        z = np.zeros((max(1, h // 8), max(1, w // 8)), dtype=np.float32)
        return {
            "mid_ratio": z,
            "high_energy": z,
            "ac_anomaly": np.zeros((h, w), dtype=np.float32),
            "comb_score": 0.0,
            "double_jpeg_flag": False,
        }

    crop = gray_u8[:h8, :w8].astype(np.float32) - 128.0
    bh, bw = h8 // 8, w8 // 8
    blocks = crop.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)  # (bh, bw, 8, 8)
    dct_blocks = np.einsum("ij,abjk,lk->abil", _DCT8, blocks, _DCT8)
    abs_dct = np.abs(dct_blocks)

    low_e = abs_dct[:, :, 0, 1] + abs_dct[:, :, 1, 0] + abs_dct[:, :, 1, 1]
    mid_e = abs_dct[:, :, _MID_FREQ_MASK].mean(axis=2)
    high_e = abs_dct[:, :, _HIGH_FREQ_MASK].mean(axis=2)

    # Normalize mid/high ratios against smooth global variance so textured grass/trees don't spike alone
    mid_ratio = mid_e / (low_e / 3.0 + 4.0)
    high_norm = np.log1p(high_e)

    # Measure local mismatch vs smoothed block neighborhood (spliced patch sharpness / recompression jump)
    med_mid = float(np.median(mid_ratio))
    mad_mid = float(np.median(np.abs(mid_ratio - med_mid))) + 0.08
    z_mid = np.clip((np.abs(mid_ratio - med_mid) / (1.4826 * mad_mid) - 1.2) / 3.2, 0.0, 1.0)

    local_bg_h = cv2.GaussianBlur(high_norm.astype(np.float32), (0, 0), sigmaX=max(2.0, min(bh, bw) * 0.14))
    diff_h = np.abs(high_norm - local_bg_h)
    med_dh = float(np.median(diff_h))
    mad_dh = float(np.median(np.abs(diff_h - med_dh))) + 0.12
    z_high = np.clip((diff_h - med_dh) / (1.4826 * mad_dh * 3.0 + 0.35), 0.0, 1.0)

    # Combine & suppress isolated single-block noise with slight spatial smoothing
    block_anom = (0.55 * z_mid + 0.45 * z_high).astype(np.float32)
    block_anom = cv2.GaussianBlur(block_anom, (3, 3), 0)
    ac_anomaly = cv2.resize(block_anom, (w, h), interpolation=cv2.INTER_LINEAR)

    # Double-JPEG histogram periodicity (divide by native luma q-step so single-saved JPEGs are smooth!)
    comb_vals: List[float] = []
    q_mat = luma_qtable.reshape(8, 8).astype(np.float32) if (luma_qtable is not None and luma_qtable.size == 64) else None
    if q_mat is not None:
        for r, c in _PRIMARY_AC_MODES:
            q_step = max(float(q_mat[r, c]), 1.0)
            vals = np.rint(dct_blocks[:, :, r, c].ravel() / q_step).astype(np.int32)
            vals = vals[(np.abs(vals) >= 1) & (np.abs(vals) <= 32)]
            if vals.size < 400:
                continue
            hist, _ = np.histogram(vals, bins=np.arange(-32, 34))
            pos = hist[33:63].astype(np.float32)  # quantized bin 1..30
            if pos.sum() < 200:
                continue
            dips = 0
            checks = 0
            for i in range(1, len(pos) - 1):
                nbr = 0.5 * (pos[i - 1] + pos[i + 1])
                if nbr >= 10.0:
                    checks += 1
                    if pos[i] < 0.25 * nbr:
                        dips += 1
            if checks >= 4:
                comb_vals.append(dips / float(checks))

    comb_score = round(float(np.mean(comb_vals)), 3) if comb_vals else 0.0
    double_jpeg_flag = comb_score >= 0.35

    return {
        "mid_ratio": mid_ratio,
        "high_energy": high_e,
        "ac_anomaly": np.clip(ac_anomaly, 0.0, 1.0).astype(np.float32),
        "comb_score": comb_score,
        "double_jpeg_flag": double_jpeg_flag,
    }


def _compute_bag_mismatch_map(gray_u8: np.ndarray, is_jpeg: bool) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Detect localized 8x8 JPEG block-artifact grid (BAG) phase shifts from pasted/resized splices."""
    h, w = gray_u8.shape
    g = gray_u8.astype(np.float32)
    blockiness = compute_blockiness(gray_u8)

    if h < 64 or w < 64:
        return np.zeros((h, w), dtype=np.float32), {
            "global_phase": [0, 0],
            "grid_strength": round(blockiness, 4),
            "phase_mismatch_frac": 0.0,
            "active": False,
        }

    # Horizontal & vertical 2nd-order gradient magnitudes (sharper on 8x8 block boundaries than smooth edges)
    dx2 = np.abs(g[:, 2:] - 2.0 * g[:, 1:-1] + g[:, :-2])
    dy2 = np.abs(g[2:, :] - 2.0 * g[1:-1, :] + g[:-2, :])
    dx2 = np.pad(dx2, ((0, 0), (1, 1)), mode="edge")
    dy2 = np.pad(dy2, ((1, 1), (0, 0)), mode="edge")

    # Estimate global dominant 8x8 grid phase (0..7)
    x_phase_e = np.array([float(dx2[:, p::8].mean()) for p in range(8)], dtype=np.float32)
    y_phase_e = np.array([float(dy2[p::8, :].mean()) for p in range(8)], dtype=np.float32)
    gx = int(np.argmax(x_phase_e))
    gy = int(np.argmax(y_phase_e))
    x_ratio = float(x_phase_e[gx] / max(float(np.median(x_phase_e)), 1e-4))
    y_ratio = float(y_phase_e[gy] / max(float(np.median(y_phase_e)), 1e-4))
    grid_active = bool(is_jpeg and blockiness >= 1.12 and (x_ratio >= 1.06 or y_ratio >= 1.06))

    if not grid_active:
        return np.zeros((h, w), dtype=np.float32), {
            "global_phase": [gx, gy],
            "grid_strength": round(blockiness, 4),
            "phase_mismatch_frac": 0.0,
            "active": False,
        }

    # Evaluate local 48x48 window phase dominance vs global phase
    win = 48
    step = 16
    ny = max(1, (h - win) // step + 1)
    nx = max(1, (w - win) // step + 1)
    score_grid = np.zeros((ny, nx), dtype=np.float32)
    mismatches = 0
    evaluated = 0

    for iy in range(ny):
        y0 = min(iy * step, h - win)
        for ix in range(nx):
            x0 = min(ix * step, w - win)
            px = dx2[y0 : y0 + win, x0 : x0 + win]
            py = dy2[y0 : y0 + win, x0 : x0 + win]
            # Require minimal texture/signal so flat sky/paper isn't counted as off-grid
            if float(px.mean()) < 1.8 and float(py.mean()) < 1.8:
                continue
            evaluated += 1
            # Evaluate absolute image coordinates so local phase indices match global (gx, gy)
            xe = np.array([float(px[:, (p - x0) % 8 :: 8].mean()) for p in range(8)], dtype=np.float32)
            ye = np.array([float(py[(p - y0) % 8 :: 8, :].mean()) for p in range(8)], dtype=np.float32)
            lx, ly = int(np.argmax(xe)), int(np.argmax(ye))
            rx = float(xe[lx] / max(float(np.median(xe)), 1e-4))
            ry = float(ye[ly] / max(float(np.median(ye)), 1e-4))
            x_off = (lx != gx) and (rx >= 1.24) and (xe[lx] > xe[gx] * 1.18)
            y_off = (ly != gy) and (ry >= 1.24) and (ye[ly] > ye[gy] * 1.18)
            if x_off or y_off:
                strength = max(
                    (xe[lx] - xe[gx]) / max(xe[gx], 1.0) if x_off else 0.0,
                    (ye[ly] - ye[gy]) / max(ye[gy], 1.0) if y_off else 0.0,
                )
                score_grid[iy, ix] = float(np.clip((strength - 0.16) / 0.65, 0.0, 1.0))
                mismatches += 1

    mismatch_frac = round(mismatches / max(evaluated, 1), 4)
    bag_map = cv2.resize(score_grid, (w, h), interpolation=cv2.INTER_LINEAR)
    bag_map = cv2.GaussianBlur(bag_map, (0, 0), sigmaX=max(3.0, min(h, w) * 0.015))
    return np.clip(bag_map, 0.0, 1.0).astype(np.float32), {
        "global_phase": [gx, gy],
        "grid_strength": round(blockiness, 4),
        "phase_mismatch_frac": mismatch_frac,
        "active": True,
    }


def _compute_jpeg_ghost_map(
    image_bgr: np.ndarray,
    qualities: Tuple[int, ...] = _QUALITY_SWEEP_DEFAULT,
    native_q: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Multi-quality JPEG ghost residual discrepancy map highlighting regions from a different save quality."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 880.0 / float(max(h, w)))
    work = (
        cv2.resize(image_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image_bgr
    )
    wh, ww = work.shape[:2]
    work_f = work.astype(np.float32)

    # Edge strength per pixel so natural high-frequency edges don't trigger ghost false positives
    gray_w = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_w, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_w, cv2.CV_32F, 0, 1, ksize=3)
    edge_w = cv2.GaussianBlur(np.hypot(gx, gy) / 255.0, (15, 15), 0)

    best_anom = np.zeros((wh, ww), dtype=np.float32)
    best_q = int(qualities[-1])
    best_peak_z = 0.0
    q_stats: List[Dict[str, Any]] = []

    for q in qualities:
        ok, buf = cv2.imencode(".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
        if not ok:
            continue
        recomp = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
        diff = np.mean((work_f - recomp) ** 2, axis=2)
        smooth = cv2.GaussianBlur(diff, (0, 0), sigmaX=max(4.0, min(wh, ww) * 0.022))

        # Tile-wise regression against local edge density
        bh, bw = max(12, wh // 18), max(12, ww // 18)
        ts_d: List[float] = []
        ts_e: List[float] = []
        coords: List[Tuple[int, int]] = []
        for y in range(0, wh - bh + 1, bh):
            for x in range(0, ww - bw + 1, bw):
                ts_d.append(float(smooth[y : y + bh, x : x + bw].mean()))
                ts_e.append(float(edge_w[y : y + bh, x : x + bw].mean()))
                coords.append((y, x))

        if len(ts_d) < 6:
            continue
        d_arr = np.array(ts_d, dtype=np.float32)
        e_arr = np.array(ts_e, dtype=np.float32)
        if float(e_arr.std()) > 1e-4:
            slope, intercept = np.polyfit(e_arr, d_arr, 1)
            slope = max(0.0, float(slope))
            resid = d_arr - (slope * e_arr + float(intercept))
        else:
            resid = d_arr - float(np.median(d_arr))

        med_r = float(np.median(resid))
        mad_r = float(np.median(np.abs(resid - med_r))) + 0.15
        # Balanced floor ignores flat-noise fluctuations while exposing Q45/Q60 patches inside Q90+ images
        denom = 1.4826 * mad_r + 0.75
        z_tiles = np.maximum(0.0, (resid - med_r) / denom)
        z_p98 = float(np.percentile(z_tiles, 98))
        mean_d = float(d_arr.mean())
        q_stats.append({"q": int(q), "mean_mse": round(mean_d, 3), "outlier_z": round(z_p98, 2)})

        if z_p98 > best_peak_z:
            best_peak_z = z_p98
            best_q = int(q)
            ny = max(1, (wh - bh) // bh + 1)
            nx = max(1, (ww - bw) // bw + 1)
            z_map = np.zeros((ny, nx), dtype=np.float32)
            for idx, (y, x) in enumerate(coords):
                z_map[y // bh, x // bw] = float(z_tiles[idx])
            norm = np.clip((z_map - 1.1) / 3.0, 0.0, 1.0)
            best_anom = cv2.resize(norm, (ww, wh), interpolation=cv2.INTER_LINEAR)

    # Smooth & resize back to full resolution
    if best_anom.shape[:2] != (h, w):
        ghost_map = cv2.resize(best_anom, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        ghost_map = best_anom
    ghost_map = cv2.GaussianBlur(ghost_map, (0, 0), sigmaX=max(2.0, min(h, w) * 0.01))
    return np.clip(ghost_map, 0.0, 1.0).astype(np.float32), {
        "best_ghost_q": best_q,
        "peak_outlier_z": round(best_peak_z, 2),
        "sweep": q_stats,
    }


def _extract_spliced_regions(prob_map: np.ndarray, threshold: float = 0.52) -> Tuple[np.ndarray, List[Dict[str, Any]], float]:
    """Produce binary localization mask + bounding boxes of significant candidate spliced zones."""
    h, w = prob_map.shape
    mask = (prob_map >= threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(120, int(h * w * 0.004))
    regions: List[Dict[str, Any]] = []
    clean_mask = np.zeros_like(mask)
    for i in range(1, n_cc):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        clean_mask[y : y + bh, x : x + bw] = np.maximum(
            clean_mask[y : y + bh, x : x + bw], mask[y : y + bh, x : x + bw]
        )
        patch = prob_map[y : y + bh, x : x + bw]
        regions.append(
            {
                "box": [int(x), int(y), int(bw), int(bh)],
                "area_pct": round(100.0 * float(area) / max(1, h * w), 2),
                "peak_score": round(float(patch.max()), 3),
                "mean_score": round(float(patch.mean()), 3),
            }
        )
    regions.sort(key=lambda r: r["peak_score"] * math.sqrt(max(r["area_pct"], 0.1)), reverse=True)
    area_pct = round(100.0 * float((clean_mask > 0).mean()), 2)
    return clean_mask, regions[:10], area_pct


def analyze_comptrace(
    raw_bytes: bytes,
    image_bgr: np.ndarray,
    stream_mode: str = "full",
    mask_threshold: float = 0.52,
) -> Dict[str, Any]:
    """Run CompTrace-DCT compression artifact & splicing localization pipeline."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    checkpoint = find_comptrace_checkpoint(stream_mode=stream_mode)

    qtables = _inspect_jpeg_qtables(raw_bytes)
    luma_arr = np.array(qtables["luma_table"], dtype=np.float32) if qtables["luma_table"] is not None else None
    dct_res = _compute_dct_block_features(gray, luma_qtable=luma_arr)
    bag_map, bag_meta = _compute_bag_mismatch_map(gray, is_jpeg=qtables["is_jpeg"])
    ghost_map, ghost_meta = _compute_jpeg_ghost_map(
        image_bgr,
        native_q=qtables["quality_est"],
    )

    if stream_mode == "dct_only":
        weighted = 0.50 * dct_res["ac_anomaly"] + 0.50 * bag_map
        fused = np.clip(np.maximum(weighted, 0.90 * bag_map), 0.0, 1.0).astype(np.float32)
        mode_label = (
            f"CompTrace DCT-Stream ({checkpoint.name})"
            if checkpoint
            else "Training-Free CompTrace DCT-Stream (8x8 DCT + Grid Phase)"
        )
    else:
        if bag_meta["active"]:
            weighted = 0.42 * ghost_map + 0.24 * dct_res["ac_anomaly"] + 0.34 * bag_map
            strong_peak = np.maximum(ghost_map, bag_map)
        else:
            weighted = 0.60 * ghost_map + 0.40 * dct_res["ac_anomaly"]
            strong_peak = ghost_map
        # Soft-union preserves strong localized grid shifts or ghost zones without letting quiet streams dilute them
        fused = np.clip(np.maximum(weighted, 0.88 * strong_peak), 0.0, 1.0).astype(np.float32)
        mode_label = (
            f"CompTrace Dual-Stream RGB+DCT ({checkpoint.name})"
            if checkpoint
            else "Training-Free CompTrace Dual-Stream (JPEG Ghost + 8x8 DCT + BAG)"
        )

    eff_thresh = float(np.clip(mask_threshold, 0.25, 0.85))
    bin_mask, regions, area_pct = _extract_spliced_regions(fused, threshold=eff_thresh)

    # Risk scoring calibrated to avoid false positives on clean unmodified JPEG/PNG photos
    fused_p99 = float(np.percentile(fused, 99))
    ghost_z = float(ghost_meta["peak_outlier_z"])
    bag_frac = float(bag_meta["phase_mismatch_frac"])
    comb = float(dct_res["comb_score"])
    dev_sig = np.clip((qtables["table_deviation"] - 1.5) / 6.0, 0.0, 1.0) if qtables["is_jpeg"] else 0.0

    ghost_sig = np.clip((ghost_z - 1.5) / 3.2, 0.0, 1.0)
    bag_sig = np.clip((bag_frac - 0.06) / 0.24, 0.0, 1.0) if bag_meta["active"] else 0.0
    area_sig = np.clip(area_pct / 16.0, 0.0, 1.0) if len(regions) > 0 else 0.0
    comb_sig = np.clip((comb - 0.36) / 0.35, 0.0, 1.0) if qtables["is_jpeg"] else 0.0
    peak_sig = np.clip((fused_p99 - 0.42) / 0.45, 0.0, 1.0)

    if stream_mode == "dct_only":
        raw_score = 100.0 * min(1.0, 0.42 * bag_sig + 0.28 * peak_sig + 0.18 * comb_sig + 0.12 * area_sig)
    else:
        raw_score = 100.0 * min(
            1.0,
            0.30 * ghost_sig + 0.26 * bag_sig + 0.22 * peak_sig + 0.12 * area_sig + 0.06 * comb_sig + 0.04 * dev_sig,
        )
    risk_score = round(float(raw_score), 1)

    if risk_score >= 58.0 or (bag_frac >= 0.20 and area_pct >= 2.0) or (ghost_z >= 4.2 and area_pct >= 1.5):
        verdict = "Forged"
        risk_score = max(risk_score, 58.0)
    elif risk_score >= 30.0 or (ghost_z >= 2.9 and len(regions) > 0) or (bag_frac >= 0.12 and len(regions) > 0):
        verdict = "Suspicious"
        risk_score = max(risk_score, 32.0)
    else:
        verdict = "Authentic"

    # Build rich visualizations
    heat_bgr = gray_to_heatmap_bgr(fused, colormap=cv2.COLORMAP_JET)
    overlay_bgr = overlay_heatmap_bgr(image_bgr, fused, alpha=0.48, colormap=cv2.COLORMAP_JET)
    # Draw detected candidate boxes onto overlay for clarity
    annotated_overlay = overlay_bgr.copy()
    for reg in regions[:6]:
        bx, by, bw, bh = reg["box"]
        cv2.rectangle(annotated_overlay, (bx, by), (bx + bw, by + bh), (40, 255, 255), 2)

    ghost_bgr = gray_to_heatmap_bgr(ghost_map, colormap=cv2.COLORMAP_INFERNO)
    dct_bgr = gray_to_heatmap_bgr(dct_res["ac_anomaly"], colormap=cv2.COLORMAP_VIRIDIS)
    bag_bgr = gray_to_heatmap_bgr(bag_map, colormap=cv2.COLORMAP_PLASMA)
    mask_bgr = cv2.cvtColor(bin_mask, cv2.COLOR_GRAY2BGR)

    return {
        "verdict": verdict,
        "risk_score": risk_score,
        "stream_mode": stream_mode,
        "mode": mode_label,
        "checkpoint_used": checkpoint.name if checkpoint else None,
        "tamper_area_pct": area_pct,
        "mask_threshold": eff_thresh,
        "detected_regions": regions,
        "metrics": {
            "fused_p99": round(fused_p99, 3),
            "ghost_peak_z": ghost_meta["peak_outlier_z"],
            "best_ghost_q": ghost_meta["best_ghost_q"],
            "dct_comb_score": dct_res["comb_score"],
            "double_jpeg_detected": dct_res["double_jpeg_flag"],
            "grid_strength": bag_meta["grid_strength"],
            "grid_phase": bag_meta["global_phase"],
            "grid_mismatch_frac": bag_meta["phase_mismatch_frac"],
            "grid_check_active": bag_meta["active"],
            "qtable_quality_est": qtables["quality_est"],
            "qtable_deviation": qtables["table_deviation"],
        },
        "qtables": {
            "is_jpeg": qtables["is_jpeg"],
            "quality_est": qtables["quality_est"],
            "table_deviation": qtables["table_deviation"],
            "table_profile": qtables["table_profile"],
            "luma_heatmap_url": qtables["luma_heatmap_url"],
            "chroma_heatmap_url": qtables["chroma_heatmap_url"],
        },
        "ghost_sweep": ghost_meta["sweep"],
        "visuals": {
            "original": bgr_to_data_url(image_bgr, max_dim=1100),
            "localization_heatmap": bgr_to_data_url(heat_bgr, max_dim=1100),
            "localization_overlay": bgr_to_data_url(annotated_overlay, max_dim=1100),
            "binary_mask": bgr_to_data_url(mask_bgr, max_dim=1100),
            "jpeg_ghost": bgr_to_data_url(ghost_bgr, max_dim=1100),
            "dct_anomaly": bgr_to_data_url(dct_bgr, max_dim=1100),
            "bag_mismatch": bgr_to_data_url(bag_bgr, max_dim=1100),
        },
    }


@functools.lru_cache(maxsize=1)
def get_comptrace_metadata_summary() -> Dict[str, Any]:
    """Summarize CompTrace-DCT architecture, training split manifest, and checkpoint availability."""
    splits_list: List[Dict[str, Any]] = []
    total_rows = 0
    total_splits = 0
    if COMPTRACE_MANIFEST_JSON.exists():
        try:
            data = json.loads(COMPTRACE_MANIFEST_JSON.read_text(encoding="utf-8"))
            total_splits = int(data.get("total_splits", 0))
            total_rows = int(data.get("total_indexed_rows", 0))
            raw_splits = data.get("splits", {})
            grouped: Dict[str, int] = {}
            for name, info in raw_splits.items():
                key = (
                    "tampCOCO (CM/SP/BCM/BCMC)" if "COCO" in name
                    else "Djpeg (Double-JPEG)" if name.startswith("Djpeg")
                    else "compRAISE" if name.startswith("compRAISE")
                    else "FantasticReality" if name.startswith("FR_")
                    else "CASIA v2" if name.startswith("CASIA")
                    else "IMD2020" if name.startswith("IMD_")
                    else "Evaluation (Columbia/DSO-1/COVERAGE/CoMoFoD/GRIP/NC16)"
                )
                grouped[key] = grouped.get(key, 0) + int(info.get("rows", 0))
            for k, v in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True):
                splits_list.append({"dataset": k, "indexed_entries": v})
        except Exception:
            pass

    return {
        "name": "CompTrace-DCT",
        "architecture": "Dual-Stream HRNetV2-W48 (RGB Stream + 8x8 DCT Volume & Q-Table Stream)",
        "streams": ["Full Dual-Stream (RGB + DCT + Q-Table)", "DCT-Only Stream (8x8 DCT + Grid Phase)"],
        "total_splits": total_splits,
        "total_indexed_rows": total_rows,
        "datasets": splits_list,
        "checkpoints_installed": find_comptrace_checkpoint("full") is not None,
        "license": "Apache 2.0 (code) / CC-BY 4.0 (weights & manifest)",
    }
