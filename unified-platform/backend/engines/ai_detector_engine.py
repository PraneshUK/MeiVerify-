"""AI-Generated Media Metadata, EXIF & C2PA Analyzer (ai-image-detector-main / VerifAI)."""

from __future__ import annotations

import io
import re
import time
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

from backend.utils import bgr_to_data_url


def compute_npr_map(image_bgr: np.ndarray) -> np.ndarray:
    """Neighboring Pixel Relationships helper used by video boundary forensics."""
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    small = cv2.resize(rgb, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_NEAREST)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    res = np.abs(rgb - up).mean(axis=2)
    m = float(res.max())
    return (res / m if m > 1e-6 else res).astype(np.float32)

_AI_MARKERS = [
    ("trainedalgorithmicmedia", "IPTC/C2PA Trained Algorithmic Media tag"),
    ("made with google ai", "Google AI / SynthID provenance tag"),
    ("synthid", "Google SynthID marker"),
    ("google ai", "Google AI provenance tag"),
    ("imagen", "Google Imagen marker"),
    ("gemini", "Google Gemini marker"),
    ("chatgpt", "OpenAI ChatGPT marker"),
    ("gpt-4o", "OpenAI GPT-4o marker"),
    ("openai", "OpenAI generator marker"),
    ("dall-e", "DALL-E generator marker"),
    ("dalle", "DALL-E marker"),
    ("midjourney", "Midjourney generator marker"),
    ("stable diffusion", "Stable Diffusion marker"),
    ("comfyui", "ComfyUI workflow metadata"),
    ("a1111", "Automatic1111 metadata"),
    ("automatic1111", "Automatic1111 metadata"),
    ("novelai", "NovelAI metadata"),
    ("nai_generated", "NovelAI marker"),
    ("dreamstudio", "DreamStudio marker"),
    ("dream studio", "DreamStudio marker"),
    ("invoke-ai", "InvokeAI metadata"),
    ("invokeai", "InvokeAI metadata"),
    ("sd-metadata", "Stable Diffusion metadata"),
    ("flux", "Black Forest Labs Flux marker"),
    ("sdxl", "SDXL model marker"),
    ("firefly", "Adobe Firefly marker"),
    ("ideogram", "Ideogram generator marker"),
    ("recraft", "Recraft generator marker"),
    ("c2pa", "C2PA content credential manifest"),
]


def analyze_image_metadata(raw_bytes: bytes) -> Dict[str, Any]:
    """Enhanced VerifAI byte/EXIF/XMP/PNG metadata & entropy analyzer."""
    n_bytes = len(raw_bytes)
    is_jpeg = n_bytes >= 2 and raw_bytes[0] == 0xFF and raw_bytes[1] == 0xD8
    is_png = n_bytes >= 2 and raw_bytes[0] == 0x89 and raw_bytes[1] == 0x50

    ai_signals = 0.0
    details: List[str] = []
    explicit_ai = False
    verified_camera = False

    # 1. Inspect PIL info chunks + EXIF camera hardware tags
    pil_text_blobs: List[str] = []
    camera_tags: List[str] = []
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            for k, v in (im.info or {}).items():
                if isinstance(v, (str, bytes)):
                    s = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
                    pil_text_blobs.append(f"{k}: {s[:4000]}")
            exif = im.getexif()
            if exif:
                make = str(exif.get(271, "") or "").strip()
                model = str(exif.get(272, "") or "").strip()
                software = str(exif.get(305, "") or "").strip()
                if make or model:
                    verified_camera = True
                    camera_tags.append(f"{make} {model}".strip())
                if software:
                    pil_text_blobs.append(f"Software: {software}")
    except Exception:
        pass

    if is_jpeg:
        has_exif = verified_camera or (b"Exif" in raw_bytes[:8192])
        if verified_camera:
            details.append(f"Camera hardware EXIF detected ({', '.join(camera_tags)})")
        elif has_exif:
            details.append("EXIF metadata header present")
        else:
            ai_signals += 18.0
            details.append("No EXIF metadata header found (common in web/AI exports)")

    # 2. Scan raw bytes (head + tail up to 160 KB) + PIL info text for AI/C2PA markers
    scan_bytes = raw_bytes[:120_000] + (raw_bytes[-40_000:] if n_bytes > 120_000 else b"")
    meta_str = (scan_bytes.decode("ascii", errors="ignore") + "\n" + "\n".join(pil_text_blobs)).lower()

    for marker, label in _AI_MARKERS:
        # Word-bound short alphanumeric markers to prevent false matches (e.g. "dallas", "fluxing")
        if re.search(rf"(?<![a-z0-9]){re.escape(marker)}(?![a-z0-9])", meta_str):
            ai_signals += 68.0
            explicit_ai = True
            details.append(f"{label} detected")
            break

    if is_png:
        if "parameters" in meta_str and ("steps" in meta_str or "sampler" in meta_str):
            ai_signals += 60.0
            explicit_ai = True
            details.append("PNG Stable Diffusion generation parameters detected")
        if "prompt" in meta_str and ("negative" in meta_str or "workflow" in meta_str):
            ai_signals += 55.0
            explicit_ai = True
            details.append("PNG ComfyUI / prompt metadata detected")

    # 3. Byte Shannon entropy
    sample = raw_bytes[:20_000]
    if sample:
        counts = np.bincount(np.frombuffer(sample, dtype=np.uint8), minlength=256)
        probs = counts[counts > 0] / float(len(sample))
        entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        entropy = 0.0

    if 7.55 < entropy < 7.95 and not verified_camera:
        ai_signals += 6.0
        details.append(f"High-uniformity byte entropy ({entropy:.2f} bits/byte, typical of compressed/synthetic exports)")
    else:
        details.append(f"Byte Shannon entropy {entropy:.2f} bits/byte")

    if is_jpeg and not verified_camera and 200_000 < n_bytes < 800_000:
        ai_signals += 4.0

    if verified_camera and not explicit_ai:
        ai_score = 4.0
        human_score = 96.0
    else:
        ai_score = min(99.0, ai_signals)
        human_score = 100.0 - ai_score
        if ai_score < 10.0 and not is_jpeg:
            human_score = 80.0

    summary = details[0] if details else "No strong AI indicators in metadata"
    return {
        "aiScore": round(ai_score, 2),
        "humanScore": round(human_score, 2),
        "entropy": round(entropy, 3),
        "is_jpeg": is_jpeg,
        "is_png": is_png,
        "verified_camera": verified_camera,
        "explicit_ai_marker": explicit_ai,
        "signals": details,
        "details": summary,
    }


def run_ai_image_detection(raw_bytes: bytes, image_bgr: np.ndarray, include_cloud: bool = False) -> Dict[str, Any]:
    """Run AI media inspection using exclusively Metadata, EXIF & C2PA Analyzer (VerifAI)."""
    t0 = time.perf_counter()
    meta_res = analyze_image_metadata(raw_bytes)

    ai_score = round(float(meta_res["aiScore"]), 2)
    human_score = round(100.0 - ai_score, 2)
    model_verdict = "ai" if ai_score > human_score else "human"

    models: List[Dict[str, Any]] = [
        {
            "model": "Metadata, EXIF & C2PA Analyzer (VerifAI)",
            "modelId": "local/metadata-entropy",
            "architecture": "EXIF / C2PA / Prompt Chunk / Entropy Engine",
            "weight": 1.0,
            "aiScore": ai_score,
            "humanScore": human_score,
            "verdict": model_verdict,
            "details": meta_res["details"],
        }
    ]

    ai_votes = 1 if model_verdict == "ai" else 0
    human_votes = 1 if model_verdict == "human" else 0
    final_verdict = model_verdict
    confidence = round(min(99.9, max(ai_score, human_score)), 1)
    consensus = "explicit" if meta_res["explicit_ai_marker"] else ("camera-verified" if meta_res["verified_camera"] else "metadata-only")
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "verdict": final_verdict,
        "verdict_label": {"ai": "AI GENERATED", "human": "LIKELY REAL"}[final_verdict],
        "confidence": confidence,
        "combinedAiScore": ai_score,
        "combinedHumanScore": human_score,
        "consensusLevel": consensus,
        "majorityAgreement": 100.0,
        "aiVotes": ai_votes,
        "humanVotes": human_votes,
        "totalModels": 1,
        "analysisTimeMs": elapsed_ms,
        "models": models,
        "metadata": meta_res,
        "visuals": {
            "original": bgr_to_data_url(image_bgr, max_dim=900),
        },
    }
