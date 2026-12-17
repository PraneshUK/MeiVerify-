"""Copy-Move Forgery Detection Engine combining DocAuth-master (ORB+RANSAC) & Document-Tampering-Detection-main (displacement clustering)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from backend.utils import bgr_to_data_url, gray_to_heatmap_bgr, overlay_heatmap_bgr


def _patch_is_verified(
    gray: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    r: int = 10,
    min_std: float = 12.0,
    min_ncc: float = 0.80,
) -> bool:
    """Verify two matched keypoints represent true 2D textured copy-move patches (not uniform/1D lines)."""
    h, w = gray.shape
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    if not (r <= x1 < w - r and r <= y1 < h - r and r <= x2 < w - r and r <= y2 < h - r):
        return False
    patch1 = gray[y1 - r : y1 + r + 1, x1 - r : x1 + r + 1].astype(np.float32)
    patch2 = gray[y2 - r : y2 + r + 1, x2 - r : x2 + r + 1].astype(np.float32)
    s1, s2 = float(patch1.std()), float(patch2.std())
    if s1 < min_std or s2 < min_std:
        return False
    ex = float(np.abs(gx[y1 - r : y1 + r + 1, x1 - r : x1 + r + 1]).mean())
    ey = float(np.abs(gy[y1 - r : y1 + r + 1, x1 - r : x1 + r + 1]).mean())
    if min(ex, ey) < 0.20 * max(ex, ey, 1e-5):
        return False
    ncc = float(np.mean((patch1 - patch1.mean()) * (patch2 - patch2.mean())) / (s1 * s2 + 1e-6))
    return ncc >= min_ncc


def _orb_ransac(
    gray: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    nfeatures: int = 5000,
    min_dist: float = 20.0,
    min_match_count: int = 10,
) -> Dict[str, Any]:
    """DocAuth-master ORB + RANSAC homography detector with NCC & 2D texture verification."""
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp, des = orb.detectAndCompute(gray, None)

    if des is None or len(kp) < 2:
        return {
            "score": 0.0,
            "inliers": 0,
            "good_matches": 0,
            "keypoints": len(kp) if kp else 0,
            "mask": np.zeros_like(gray, dtype=np.uint8),
            "pairs": [],
        }

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des, des, k=3)
    good_matches = []
    for m_list in raw_matches:
        for m in m_list[1:]:
            if m.distance > 38:
                continue
            pt1 = kp[m.queryIdx].pt
            pt2 = kp[m.trainIdx].pt
            if math.hypot(pt1[0] - pt2[0], pt1[1] - pt2[1]) > min_dist:
                if _patch_is_verified(gray, gx, gy, pt1, pt2, min_ncc=0.78):
                    good_matches.append(m)
                    break

    mask_out = np.zeros(gray.shape, dtype=np.uint8)
    inlier_count = 0
    pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    score = 0.0

    if len(good_matches) >= min_match_count:
        src_pts = np.float32([kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        _, ransac_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if ransac_mask is not None:
            inliers = ransac_mask.ravel().tolist()
            inlier_count = int(sum(inliers))
            score = min(1.0, inlier_count / max(1, len(good_matches)))
            for m, is_inlier in zip(good_matches, inliers):
                if is_inlier:
                    pt1 = tuple(map(int, kp[m.queryIdx].pt))
                    pt2 = tuple(map(int, kp[m.trainIdx].pt))
                    pairs.append((pt1, pt2))
                    cv2.circle(mask_out, pt1, 6, 255, -1)
                    cv2.circle(mask_out, pt2, 6, 255, -1)
                    cv2.line(mask_out, pt1, pt2, 160, 1)

    return {
        "score": round(float(score), 4),
        "inliers": inlier_count,
        "good_matches": len(good_matches),
        "keypoints": len(kp),
        "mask": mask_out,
        "pairs": pairs,
    }


def _displacement_clusters(
    gray: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    n_features: int = 2000,
    min_distance: float = 40.0,
    offset_bin: float = 8.0,
    min_cluster: int = 5,
    blur_sigma: float = 15.0,
) -> Dict[str, Any]:
    """Document-Tampering-Detection-main offset-bucket copy-move self-similarity detector."""
    h, w = gray.shape
    orb = cv2.ORB_create(nfeatures=n_features)
    kp, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(kp) < min_cluster * 2:
        return {
            "heatmap": np.zeros((h, w), dtype=np.float32),
            "peak_cluster_size": 0,
            "num_clusters": 0,
            "top_clusters": [],
            "score": 0.0,
            "cluster_pairs": [],
        }

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(desc, desc, k=4)
    buckets: Dict[Tuple[int, int], List[Tuple[Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)

    for cand in matches:
        for m in cand:
            if m.queryIdx == m.trainIdx or m.distance > 36:
                continue
            x1, y1 = kp[m.queryIdx].pt
            x2, y2 = kp[m.trainIdx].pt
            if (x1 - x2) ** 2 + (y1 - y2) ** 2 < min_distance ** 2:
                continue
            if not _patch_is_verified(gray, gx, gy, (x1, y1), (x2, y2), min_ncc=0.80):
                continue
            dx, dy = x2 - x1, y2 - y1
            if (dx, dy) < (0, 0):
                dx, dy = -dx, -dy
                pt_a, pt_b = (x2, y2), (x1, y1)
            else:
                pt_a, pt_b = (x1, y1), (x2, y2)
            key = (int(round(dx / offset_bin)), int(round(dy / offset_bin)))
            buckets[key].append((pt_a, pt_b))
            break

    valid = sorted(
        [(k, v) for k, v in buckets.items() if len(v) >= min_cluster],
        key=lambda kv: len(kv[1]),
        reverse=True,
    )

    acc = np.zeros((h, w), dtype=np.float32)
    cluster_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    top_clusters = []

    for key, pts in valid[:15]:
        top_clusters.append(
            {
                "dx_px": int(key[0] * offset_bin),
                "dy_px": int(key[1] * offset_bin),
                "pair_count": len(pts),
            }
        )
        for (x1, y1), (x2, y2) in pts:
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cluster_pairs.append((p1, p2))
            for px, py in (p1, p2):
                if 0 <= py < h and 0 <= px < w:
                    cv2.circle(acc, (px, py), 10, 1.0, -1)

    if acc.max() > 0:
        acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
        acc = np.clip(acc / float(acc.max()), 0.0, 1.0).astype(np.float32)

    peak_size = len(valid[0][1]) if valid else 0
    cluster_score = min(1.0, peak_size / 25.0)
    return {
        "heatmap": acc,
        "peak_cluster_size": peak_size,
        "num_clusters": len(valid),
        "top_clusters": top_clusters[:6],
        "score": round(float(cluster_score), 4),
        "cluster_pairs": cluster_pairs,
    }


def _annotate_regions(image_bgr: np.ndarray, mask_u8: np.ndarray, min_area: int = 100) -> Tuple[np.ndarray, int]:
    """DocAuth-master bounding box annotation over detected duplicate clusters."""
    out = image_bgr.copy()
    binary = (mask_u8 > 0).astype(np.uint8) * 255
    dilated = cv2.dilate(binary, np.ones((15, 15), np.uint8), iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box_count = 0
    for c in contours:
        if cv2.contourArea(c) >= min_area:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w, y + h), (35, 220, 110), 2)
            box_count += 1
    return out, box_count


def detect_copy_move_combined(
    image_bgr: np.ndarray,
    nfeatures: int = 4000,
    min_distance: float = 32.0,
    min_cluster: int = 5,
) -> Dict[str, Any]:
    """Run unified Copy-Move Forgery inspection combining ORB+RANSAC & Displacement Clustering."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    orb_res = _orb_ransac(gray, gx, gy, nfeatures=nfeatures, min_dist=min(20.0, min_distance))
    disp_res = _displacement_clusters(gray, gx, gy, n_features=min(nfeatures, 2500), min_distance=min_distance, min_cluster=min_cluster)

    # Combined suspicion score balances global homography inliers and localized displacement clusters
    combined_score = round(float(max(orb_res["score"] if orb_res["inliers"] >= 10 else 0.0, disp_res["score"] * 0.85)), 4)
    if combined_score >= 0.55 or disp_res["peak_cluster_size"] >= 14:
        verdict = "Forged"
    elif combined_score >= 0.20 or disp_res["num_clusters"] >= 1 or (orb_res["inliers"] >= 12 and orb_res["score"] >= 0.25):
        verdict = "Suspicious"
    else:
        verdict = "Authentic"

    # Build rich match-vector visualization showing top displacement pairs + RANSAC inliers
    match_vis = image_bgr.copy()
    for p1, p2 in disp_res["cluster_pairs"][:120]:
        cv2.circle(match_vis, p1, 4, (0, 215, 255), -1)
        cv2.circle(match_vis, p2, 4, (255, 110, 220), -1)
        cv2.line(match_vis, p1, p2, (70, 240, 180), 1, cv2.LINE_AA)
    for p1, p2 in orb_res["pairs"][:80]:
        cv2.circle(match_vis, p1, 4, (60, 80, 255), -1)
        cv2.circle(match_vis, p2, 4, (60, 80, 255), -1)
        cv2.line(match_vis, p1, p2, (90, 130, 255), 1, cv2.LINE_AA)

    # Combined heatmap overlay
    orb_heat = cv2.GaussianBlur(orb_res["mask"].astype(np.float32) / 255.0, (0, 0), sigmaX=12.0)
    if orb_heat.max() > 0:
        orb_heat = orb_heat / float(orb_heat.max())
    comb_heat = np.clip(np.maximum(disp_res["heatmap"], orb_heat * 0.85), 0.0, 1.0)
    overlay_bgr = overlay_heatmap_bgr(image_bgr, comb_heat, alpha=0.48, colormap=cv2.COLORMAP_JET)
    heat_only_bgr = gray_to_heatmap_bgr(comb_heat, colormap=cv2.COLORMAP_JET)

    binary_mask = ((comb_heat > 0.25) | (orb_res["mask"] > 0)).astype(np.uint8) * 255
    annotated_bgr, region_count = _annotate_regions(image_bgr, binary_mask)

    return {
        "verdict": verdict,
        "risk_score": round(combined_score * 100.0, 1),
        "combined_score": combined_score,
        "orb_ransac": {
            "score": orb_res["score"],
            "keypoints": orb_res["keypoints"],
            "good_matches": orb_res["good_matches"],
            "inliers": orb_res["inliers"],
        },
        "displacement_clustering": {
            "score": disp_res["score"],
            "num_clusters": disp_res["num_clusters"],
            "peak_cluster_size": disp_res["peak_cluster_size"],
            "top_clusters": disp_res["top_clusters"],
        },
        "detected_region_count": region_count,
        "visuals": {
            "original": bgr_to_data_url(image_bgr, max_dim=1100),
            "match_vectors": bgr_to_data_url(match_vis, max_dim=1100),
            "heatmap_overlay": bgr_to_data_url(overlay_bgr, max_dim=1100),
            "heatmap_only": bgr_to_data_url(heat_only_bgr, max_dim=1100),
            "annotated_regions": bgr_to_data_url(annotated_bgr, max_dim=1100),
        },
    }
