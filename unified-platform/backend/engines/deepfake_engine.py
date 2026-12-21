"""Deepfake Video & Face Detection Engine integrating Deepfake_detection_using_deep_learning-master (ResNeXt50+LSTM) & temporal/boundary forensics."""

from __future__ import annotations

import csv
import functools
import glob
import io
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

from backend.config import (
    DEEPFAKE_METADATA_CSV,
    DEEPFAKE_MODELS_DIR,
    DEEPFAKE_SAMPLE_FAKE,
    DEEPFAKE_SAMPLE_REAL,
)
from backend.engines.ai_detector_engine import compute_npr_map
from backend.engines.forensics_engine import compute_srm_residuals
from backend.engines.signature_engine import _get_resnet_encoder
from backend.utils import bgr_to_data_url, bytes_to_bgr, overlay_heatmap_bgr

ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm", ".mkv", ".gif", ".flv", ".3gp", ".m4v"}
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".bmp", ".webp", ".tif", ".tiff"}

_FACE_CASCADES: Optional[List[cv2.CascadeClassifier]] = None
_TF_112 = T.Compose(
    [
        T.Resize((112, 112)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)
_TF_224 = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# ---------------------------------------------------------------------------
# Exact ResNeXt50 + LSTM architecture from Deepfake_detection_using_deep_learning-master/Django Application/ml_app/views.py
# ---------------------------------------------------------------------------
class ResNeXtLSTM(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        latent_dim: int = 2048,
        lstm_layers: int = 1,
        hidden_dim: int = 2048,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        backbone = models.resnext50_32x4d(weights=None)
        self.model = nn.Sequential(*list(backbone.children())[:-2])
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bidirectional=bidirectional)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(2048, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        pooled = self.avgpool(fmap).view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(pooled, None)
        return fmap, self.dp(self.linear1(x_lstm[:, -1, :]))


def _get_face_cascades() -> List[Any]:
    global _FACE_CASCADES
    if _FACE_CASCADES is None:
        cls = getattr(cv2, "CascadeClassifier", None) or getattr(getattr(cv2, "objdetect", None), "CascadeClassifier", None)
        cascades: List[Any] = []
        if cls is not None and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            base = Path(cv2.data.haarcascades)
            for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
                xml = base / name
                if xml.exists():
                    c = cls(str(xml))
                    if not c.empty():
                        cascades.append(c)
        _FACE_CASCADES = cascades
    return _FACE_CASCADES


def _detect_primary_face(bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) of largest detected face, or None."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    for cascade in _get_face_cascades():
        faces = cascade.detectMultiScale(gray_eq, scaleFactor=1.12, minNeighbors=4, minSize=(36, 36))
        if len(faces) == 0:
            faces = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=3, minSize=(28, 28))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda r: int(r[2]) * int(r[3]))
            return int(x), int(y), int(x + w), int(y + h)
    return None


def _crop_with_padding(bgr: np.ndarray, box: Tuple[int, int, int, int], pad_frac: float = 0.22) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    h_img, w_img = bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px = max(12, int(bw * pad_frac))
    py = max(12, int(bh * pad_frac))
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w_img, x2 + px)
    cy2 = min(h_img, y2 + py)
    return bgr[cy1:cy2, cx1:cx2], (cx1, cy1, cx2, cy2)


def find_deepfake_checkpoint(sequence_length: int) -> Optional[Path]:
    """Mirror views.py:get_accurate_model() across workspace deepfake model directories."""
    candidates: List[Path] = []
    for folder in (DEEPFAKE_MODELS_DIR, Path(__file__).resolve().parents[2] / "models" / "deepfake"):
        if folder.exists():
            candidates.extend(Path(p) for p in glob.glob(str(folder / "*.pt")))
    if not candidates:
        return None

    seq_matches = []
    for p in candidates:
        parts = p.name.split("_")
        try:
            if len(parts) >= 4 and int(parts[3]) == sequence_length:
                acc = float(parts[1]) if len(parts) >= 2 else 0.0
                seq_matches.append((acc, p))
        except Exception:
            continue
    if seq_matches:
        seq_matches.sort(key=lambda t: t[0], reverse=True)
        return seq_matches[0][1]
    return candidates[0]


def _extract_frames(raw_bytes: bytes, filename: str, sequence_length: int) -> Tuple[List[np.ndarray], float, int, str]:
    """Extract evenly spaced frames from video bytes or single image (with EXIF orientation handling)."""
    ext = Path(filename).suffix.lower()
    if ext in ALLOWED_IMAGE_EXTS or not ext:
        try:
            img, _ = bytes_to_bgr(raw_bytes)
            return [img], 0.0, 1, "image"
        except Exception:
            if ext in ALLOWED_IMAGE_EXTS:
                raise ValueError(f"Could not decode image '{filename}'.")

    # Write temp video for cv2.VideoCapture
    suffix = ext if ext in ALLOWED_VIDEO_EXTS else ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(raw_bytes)
        tmp_path = tf.name

    frames: List[np.ndarray] = []
    fps = 0.0
    total_frames = 0
    cap = None
    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError(f"Could not decode video '{filename}'.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        est_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        seq_budget = max(1, min(int(sequence_length), 120))
        if est_total > 0:
            n_pick = min(seq_budget, est_total)
            target_idxs = set(int(i) for i in np.linspace(0, est_total - 1, num=n_pick, dtype=int))
            max_read = min(est_total, 5000)
        else:
            target_idxs = None
            max_read = 400

        sampled: List[np.ndarray] = []
        raw_frames: List[np.ndarray] = []
        idx = 0
        while idx < max_read:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            # Downscale ultra-high-res 4K/1080p phone videos while buffering to keep cloud RAM low
            fh, fw = frm.shape[:2]
            if max(fh, fw) > 720:
                sc = 720.0 / float(max(fh, fw))
                frm = cv2.resize(frm, (max(1, int(fw * sc)), max(1, int(fh * sc))), interpolation=cv2.INTER_AREA)
            if target_idxs is not None:
                if idx in target_idxs:
                    sampled.append(frm)
            else:
                raw_frames.append(frm)
            idx += 1

        if target_idxs is not None and sampled:
            total_frames = est_total
            frames = sampled
        else:
            total_frames = len(raw_frames)
            if total_frames == 0:
                raise ValueError(f"Video '{filename}' contains 0 readable frames.")
            n_pick = min(seq_budget, total_frames)
            idxs = np.linspace(0, total_frames - 1, num=n_pick, dtype=int)
            frames = [raw_frames[int(i)] for i in idxs]
    finally:
        if cap is not None:
            cap.release()
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return frames, round(fps, 2), total_frames, "video"


def _embed_face_resnet18(face_bgr: np.ndarray) -> torch.Tensor:
    enc = _get_resnet_encoder()
    pil = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
    x = _TF_224(pil).unsqueeze(0)
    with torch.no_grad():
        feat = enc(x)
        return F.normalize(feat, dim=1)


def _compute_face_forensic_heatmap(frame_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[np.ndarray, float, float]:
    """Compute SRM + NPR boundary contrast between face region and surrounding frame."""
    srm, _ = compute_srm_residuals(frame_bgr)
    npr = compute_npr_map(frame_bgr)
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box

    # Inner face vs outer ring / background mask
    face_mask = np.zeros((h, w), dtype=bool)
    face_mask[y1:y2, x1:x2] = True
    bg_mask = ~face_mask

    face_srm = float(srm[face_mask].mean()) if np.any(face_mask) else 0.0
    bg_srm = float(srm[bg_mask].mean()) if np.any(bg_mask) else max(face_srm, 1e-4)
    face_npr = float(npr[face_mask].mean()) if np.any(face_mask) else 0.0
    bg_npr = float(npr[bg_mask].mean()) if np.any(bg_mask) else max(face_npr, 1e-4)

    # Boundary band along face perimeter (swap blending artifacts concentrate on boundary)
    rim = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(rim, (x1, y1), (x2, y2), 255, thickness=max(4, min(14, (x2 - x1) // 12)))
    rim_mask = rim > 0
    rim_srm = float(srm[rim_mask].mean()) if np.any(rim_mask) else face_srm

    srm_ratio = max(face_srm, rim_srm) / max(bg_srm, 0.008)
    npr_ratio = face_npr / max(bg_npr, 0.008)

    # Build Grad-CAM-like heatmap overlay over cropped face region
    crop_comb = np.clip(0.55 * srm[y1:y2, x1:x2] + 0.45 * npr[y1:y2, x1:x2], 0.0, 1.0)
    if crop_comb.max() > 1e-6:
        crop_comb = crop_comb / float(crop_comb.max())
    crop_comb = cv2.GaussianBlur(crop_comb, (15, 15), 0)
    heat_bgr = overlay_heatmap_bgr(frame_bgr[y1:y2, x1:x2], crop_comb, alpha=0.45, colormap=cv2.COLORMAP_JET)
    return heat_bgr, round(srm_ratio, 3), round(npr_ratio, 3)


def analyze_deepfake(
    raw_bytes: bytes,
    filename: str = "video.mp4",
    sequence_length: int = 20,
) -> Dict[str, Any]:
    """Run Deepfake detection combining ResNeXt50+LSTM (if weights present) & Training-Free Temporal/Boundary Forensics."""
    frames, fps, total_frames, media_kind = _extract_frames(raw_bytes, filename, sequence_length=sequence_length)

    face_crops: List[np.ndarray] = []
    face_boxes: List[Tuple[int, int, int, int]] = []
    preprocessed_urls: List[str] = []
    face_urls: List[str] = []
    heatmap_urls: List[str] = []
    per_frame_metrics: List[Dict[str, Any]] = []

    embs: List[torch.Tensor] = []
    srm_ratios: List[float] = []
    npr_ratios: List[float] = []

    preview_stride = max(1, len(frames) // 10)
    for idx, frame in enumerate(frames):
        raw_box = _detect_primary_face(frame)
        if raw_box is None:
            continue
        crop, padded_box = _crop_with_padding(frame, raw_box, pad_frac=0.20)
        if crop.size == 0 or min(crop.shape[:2]) < 24:
            continue

        face_crops.append(crop)
        face_boxes.append(padded_box)

        heat_bgr, srm_r, npr_r = _compute_face_forensic_heatmap(frame, raw_box)
        srm_ratios.append(srm_r)
        npr_ratios.append(npr_r)
        emb = _embed_face_resnet18(crop)
        embs.append(emb)

        if idx % preview_stride == 0 and len(preprocessed_urls) < 10:
            vis_frame = frame.copy()
            x1, y1, x2, y2 = raw_box
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (45, 220, 150), 2)
            preprocessed_urls.append(bgr_to_data_url(vis_frame, max_dim=480, fmt="JPEG"))
            face_urls.append(bgr_to_data_url(crop, max_dim=300, fmt="JPEG"))
            heatmap_urls.append(bgr_to_data_url(heat_bgr, max_dim=300, fmt="JPEG"))

        per_frame_metrics.append(
            {
                "frame": idx + 1,
                "srm_contrast": srm_r,
                "npr_contrast": npr_r,
                "box": list(raw_box),
            }
        )

    if not face_crops:
        return {
            "verdict": "NO_FACE",
            "verdict_label": "NO FACE DETECTED",
            "confidence": 0.0,
            "fake_probability": 0.0,
            "media_kind": media_kind,
            "fps": fps,
            "total_frames": total_frames,
            "sampled_frames": len(frames),
            "faces_detected": 0,
            "mode": "No face found",
            "checkpoint_used": None,
            "metrics": {},
            "per_frame": [],
            "visuals": {
                "preprocessed_frames": [bgr_to_data_url(f, max_dim=480, fmt="JPEG") for f in frames[:6]],
                "face_cropped_frames": [],
                "heatmaps": [],
            },
        }

    # Check if trained ResNeXt50+LSTM weights exist
    ckpt_path = find_deepfake_checkpoint(sequence_length)
    checkpoint_used = None
    model_fake_prob: Optional[float] = None
    if ckpt_path is not None:
        try:
            model = ResNeXtLSTM(num_classes=2)
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            seq_tensors = [_TF_112(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in face_crops]
            x_seq = torch.stack(seq_tensors, dim=0).unsqueeze(0)
            with torch.no_grad():
                _, logits = model(x_seq)
                probs = F.softmax(logits, dim=1)[0]
                # Label convention in views.py: index 0 = FAKE, index 1 = REAL
                model_fake_prob = float(probs[0].item())
                checkpoint_used = ckpt_path.name
        except Exception:
            checkpoint_used = None

    # Compute temporal trajectory jitter (1st-order cosine drops + 2nd-order acceleration)
    step_dists: List[float] = []
    acc_norms: List[float] = []
    for i in range(1, len(embs)):
        cos_sim = float(F.cosine_similarity(embs[i], embs[i - 1]).item())
        step_dists.append(max(0.0, 1.0 - cos_sim))
        per_frame_metrics[i]["temporal_jitter"] = round(max(0.0, 1.0 - cos_sim), 4)
    if per_frame_metrics:
        per_frame_metrics[0]["temporal_jitter"] = 0.0

    for i in range(1, len(embs) - 1):
        acc = embs[i + 1] - 2.0 * embs[i] + embs[i - 1]
        acc_norms.append(float(torch.norm(acc).item()))

    mean_jitter = float(np.mean(step_dists)) if step_dists else 0.0
    max_jitter = float(np.max(step_dists)) if step_dists else 0.0
    mean_acc = float(np.mean(acc_norms)) if acc_norms else 0.0
    mean_srm_ratio = float(np.mean(srm_ratios))
    mean_npr_ratio = float(np.mean(npr_ratios))

    # Calibrated training-free deepfake score [0, 1]
    boundary_anomaly = float(np.clip((max(mean_srm_ratio, mean_npr_ratio) - 1.38) / 1.35, 0.0, 1.0))
    temporal_anomaly = float(np.clip((mean_jitter - 0.035) / 0.09, 0.0, 1.0)) if len(embs) >= 3 else 0.0
    spike_anomaly = float(np.clip((max_jitter - 0.08) / 0.14, 0.0, 1.0)) if len(embs) >= 3 else 0.0

    heuristic_fake = float(
        np.clip(0.45 * boundary_anomaly + 0.35 * temporal_anomaly + 0.20 * spike_anomaly, 0.04, 0.96)
    )
    fake_prob = model_fake_prob if model_fake_prob is not None else heuristic_fake
    fake_pct = round(fake_prob * 100.0, 1)

    if fake_pct >= 58.0:
        verdict = "FAKE"
        verdict_label = "DEEPFAKE DETECTED"
        confidence = fake_pct
    elif fake_pct >= 38.0:
        verdict = "SUSPICIOUS"
        verdict_label = "SUSPICIOUS FACE MOTION"
        confidence = fake_pct
    else:
        verdict = "REAL"
        verdict_label = "LIKELY REAL"
        confidence = round(100.0 - fake_pct, 1)

    return {
        "verdict": verdict,
        "verdict_label": verdict_label,
        "confidence": confidence,
        "fake_probability": fake_pct,
        "real_probability": round(100.0 - fake_pct, 1),
        "media_kind": media_kind,
        "fps": fps,
        "total_frames": total_frames,
        "sampled_frames": len(frames),
        "faces_detected": len(face_crops),
        "mode": f"ResNeXt50+LSTM ({checkpoint_used})" if checkpoint_used else "Training-Free ResNet18 Temporal + SRM/NPR Face Forensics",
        "checkpoint_used": checkpoint_used,
        "metrics": {
            "mean_srm_contrast": round(mean_srm_ratio, 3),
            "mean_npr_contrast": round(mean_npr_ratio, 3),
            "mean_temporal_jitter": round(mean_jitter, 4),
            "max_temporal_jitter": round(max_jitter, 4),
            "temporal_2nd_order_acc": round(mean_acc, 4),
        },
        "per_frame": per_frame_metrics[:40],
        "visuals": {
            "preprocessed_frames": preprocessed_urls,
            "face_cropped_frames": face_urls,
            "heatmaps": heatmap_urls,
        },
    }


def _draw_synthetic_face(canvas: np.ndarray, cx: int, cy: int, rx: int, ry: int, blink: float = 1.0, mouth_open: float = 0.2, skin_bgr: Tuple[int, int, int] = (158, 184, 218)) -> None:
    """Draw a clean, Haar-detectable human-like portrait face on canvas."""
    # Shoulders
    cv2.ellipse(canvas, (cx, cy + int(ry * 1.45)), (int(rx * 1.55), int(ry * 0.85)), 0, 180, 360, (68, 78, 105), -1)
    # Neck
    cv2.rectangle(canvas, (cx - int(rx * 0.28), cy + int(ry * 0.65)), (cx + int(rx * 0.28), cy + int(ry * 1.15)), skin_bgr, -1)
    # Head silhouette / hair
    cv2.ellipse(canvas, (cx, cy - int(ry * 0.14)), (int(rx * 1.06), int(ry * 1.08)), 0, 0, 360, (42, 34, 30), -1)
    # Face oval
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, skin_bgr, -1)
    # Subtle cheek shading for natural face detector gradients
    cv2.ellipse(canvas, (cx - int(rx * 0.42), cy + int(ry * 0.15)), (int(rx * 0.22), int(ry * 0.14)), 0, 0, 360, (138, 160, 200), -1)
    cv2.ellipse(canvas, (cx + int(rx * 0.42), cy + int(ry * 0.15)), (int(rx * 0.22), int(ry * 0.14)), 0, 0, 360, (138, 160, 200), -1)
    # Eyebrows
    eb_y = cy - int(ry * 0.34)
    cv2.line(canvas, (cx - int(rx * 0.52), eb_y), (cx - int(rx * 0.18), eb_y - 3), (36, 28, 24), 4)
    cv2.line(canvas, (cx + int(rx * 0.18), eb_y - 3), (cx + int(rx * 0.52), eb_y), (36, 28, 24), 4)
    # Eyes (sclera + iris)
    ey = cy - int(ry * 0.14)
    ex_off = int(rx * 0.35)
    eye_h = max(2, int(ry * 0.11 * blink))
    for ex in (cx - ex_off, cx + ex_off):
        cv2.ellipse(canvas, (ex, ey), (int(rx * 0.16), eye_h), 0, 0, 360, (242, 244, 246), -1)
        if eye_h > 3:
            cv2.circle(canvas, (ex, ey), max(3, int(eye_h * 0.72)), (45, 38, 34), -1)
    # Nose bridge + shadow
    cv2.line(canvas, (cx, ey + 6), (cx - 4, cy + int(ry * 0.22)), (125, 145, 180), 3)
    cv2.line(canvas, (cx - 6, cy + int(ry * 0.24)), (cx + 6, cy + int(ry * 0.24)), (115, 132, 165), 2)
    # Mouth
    my = cy + int(ry * 0.50)
    mh = max(3, int(ry * 0.14 * mouth_open))
    cv2.ellipse(canvas, (cx, my), (int(rx * 0.28), mh), 0, 0, 360, (92, 96, 155), -1)


def ensure_demo_deepfake_videos() -> None:
    """Create two lightweight sample MP4 videos (authentic smooth face vs simulated deepfake swap) if absent."""
    DEEPFAKE_SAMPLE_REAL.parent.mkdir(parents=True, exist_ok=True)
    if DEEPFAKE_SAMPLE_REAL.exists() and DEEPFAKE_SAMPLE_FAKE.exists():
        return

    rng = np.random.default_rng(42)
    w, h, n_frames = 448, 360, 20

    def _write_video(path: Path, fake_mode: bool) -> None:
        if path.exists():
            return
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
        for i in range(n_frames):
            # Subtle office-like gradient wall background
            yy, xx = np.mgrid[0:h, 0:w]
            bg = np.zeros((h, w, 3), dtype=np.float32)
            bg[:, :, 0] = 68 + 18 * np.sin(xx / 180.0)
            bg[:, :, 1] = 74 + 14 * np.cos(yy / 150.0)
            bg[:, :, 2] = 88 + 12 * np.sin((xx + yy) / 220.0)
            canvas = np.clip(bg + rng.normal(0, 2.2, bg.shape), 0, 255).astype(np.uint8)

            dx = int(round(6 * math.sin(i * 0.3)))
            dy = int(round(3 * math.cos(i * 0.3)))
            cx, cy = w // 2 + dx, h // 2 - 12 + dy
            blink = 0.25 if i in (8, 9) else 1.0
            mouth = 0.25 + 0.45 * abs(math.sin(i * 0.4))
            _draw_synthetic_face(canvas, cx, cy, rx=72, ry=92, blink=blink, mouth_open=mouth)

            if fake_mode:
                # Simulate face-swap artifacts: inner face patch from different resolution/noise + flicker
                patch = np.zeros((h, w, 3), dtype=np.uint8)
                jx = int(rng.integers(-6, 7)) if i % 3 == 0 else 0
                jy = int(rng.integers(-4, 5)) if i % 2 == 0 else 0
                alt_skin = (142, 174, 212) if i % 2 == 0 else (168, 194, 224)
                _draw_synthetic_face(patch, cx + jx, cy + jy, rx=70, ry=88, blink=1.0, mouth_open=0.8 if i % 2 == 0 else 0.15, skin_bgr=alt_skin)
                # Downscale+upscale inner face (GAN resolution mismatch) + add sharper noise inside face
                small = cv2.resize(patch, (w // 3, h // 3), interpolation=cv2.INTER_LINEAR)
                patch = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = np.zeros((h, w), dtype=np.float32)
                cv2.ellipse(mask, (cx, cy), (62, 78), 0, 0, 360, 1.0, -1)
                mask = cv2.GaussianBlur(mask, (7, 7), 0)[..., None]
                canvas = np.clip(canvas.astype(np.float32) * (1.0 - mask) + patch.astype(np.float32) * mask, 0, 255).astype(np.uint8)

            writer.write(canvas)
        writer.release()

    _write_video(DEEPFAKE_SAMPLE_REAL, fake_mode=False)
    _write_video(DEEPFAKE_SAMPLE_FAKE, fake_mode=True)


@functools.lru_cache(maxsize=1)
def get_deepfake_metadata_summary() -> Dict[str, Any]:
    """Summarize labels from Deepfake_detection_using_deep_learning-master/Model Creation/labels/Gobal_metadata.csv."""
    benchmarks = [
        {"model": "model_84_acc_10_frames_final_data.pt", "videos": 6000, "frames": 10, "accuracy": 84.21},
        {"model": "model_87_acc_20_frames_final_data.pt", "videos": 6000, "frames": 20, "accuracy": 87.79},
        {"model": "model_89_acc_40_frames_final_data.pt", "videos": 6000, "frames": 40, "accuracy": 89.35},
        {"model": "model_90_acc_60_frames_final_data.pt", "videos": 6000, "frames": 60, "accuracy": 90.59},
        {"model": "model_91_acc_80_frames_final_data.pt", "videos": 6000, "frames": 80, "accuracy": 91.50},
        {"model": "model_93_acc_100_frames_final_data.pt", "videos": 6000, "frames": 100, "accuracy": 93.59},
    ]
    real_count, fake_count = 0, 0
    if DEEPFAKE_METADATA_CSV.exists():
        try:
            with open(DEEPFAKE_METADATA_CSV, "r", encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    if len(row) >= 2:
                        lbl = row[1].strip().upper()
                        if lbl == "REAL":
                            real_count += 1
                        elif lbl == "FAKE":
                            fake_count += 1
        except Exception:
            pass
    return {
        "architecture": "ResNeXt-50 (32x4d) + 1-Layer LSTM (2048-D)",
        "dataset_labels_total": real_count + fake_count,
        "dataset_real_count": real_count,
        "dataset_fake_count": fake_count,
        "checkpoints_installed": find_deepfake_checkpoint(20) is not None,
        "benchmarks": benchmarks,
    }
