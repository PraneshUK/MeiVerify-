"""Unified FastAPI application serving REST APIs, workspace samples, research data, and React SPA."""

from __future__ import annotations

import hmac
import json
import os
import socket
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    COMPTRACE_SAMPLE_DEMO,
    COMPTRACE_SAMPLE_REF,
    COPY_MOVE_RESULTS_DIR,
    COPY_MOVE_SAMPLES_DIR,
    DEEPFAKE_ARCH_IMAGE,
    DEEPFAKE_SAMPLE_FAKE,
    DEEPFAKE_SAMPLE_REAL,
    DOCVERIFY_ARTIFACTS_DIR,
    DOCX_SAMPLE_PATH,
    FRONTEND_DIR,
    SIGNATURE_DATA_DIR,
    TAMPER_FIGURES_DIR,
    WEBSITE_DESIGN_DIR,
)
from backend.engines.ai_detector_engine import run_ai_image_detection
from backend.engines.comptrace_engine import analyze_comptrace, get_comptrace_metadata_summary
from backend.engines.copy_move_engine import detect_copy_move_combined
from backend.engines.deepfake_engine import (
    analyze_deepfake,
    ensure_demo_deepfake_videos,
    get_deepfake_metadata_summary,
)
from backend.engines.docx_engine import analyze_docx_package, build_sample_docx, is_docx_bytes
from backend.engines.forensics_engine import run_full_forensics
from backend.engines.research_hub import (
    load_conference_papers,
    load_docverify_benchmarks,
    load_synthscope_benchmarks,
    load_synthscope_registry,
)
from backend.engines.signature_engine import list_signature_writers, verify_signatures
from backend.engines.tamper_lab_engine import apply_perturbation_stress, generate_synthetic_tamper_sample
from backend.store import ScanStore
from backend.utils import bytes_to_bgr, make_thumbnail_data_url

app = FastAPI(title="MeiVerify — Unified Forensic & AI Authenticity Platform", version="1.0.0")
_raw_origins = os.getenv("DOCAUTH_ALLOWED_ORIGINS", "").strip()
_ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]
if _ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ALLOWED_ORIGINS,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Admin-Token"],
    )

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-eval'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


@app.middleware("http")
async def _security_and_cache_headers(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".js", ".css")):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Content-Security-Policy", _CSP_HEADER)
    return response

store = ScanStore()


def _get_lan_url() -> Optional[str]:
    port = os.getenv("DOCAUTH_PORT", "8050")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return f"http://{ip}:{port}"
    except Exception:
        pass
    return None


@app.get("/api/health")
def health() -> Dict[str, Any]:
    reg = load_synthscope_registry()
    papers = load_conference_papers()
    df_meta = get_deepfake_metadata_summary()
    ct_meta = get_comptrace_metadata_summary()
    return {
        "status": "ok",
        "lan_url": _get_lan_url(),
        "registered_detectors": len(reg.get("models", [])),
        "conference_papers": len(papers.get("papers", [])),
        "copy_move_samples": len(list((COPY_MOVE_SAMPLES_DIR).glob("*"))) if COPY_MOVE_SAMPLES_DIR.exists() else 0,
        "signature_writers": len(list_signature_writers()),
        "deepfake_labels": df_meta.get("dataset_labels_total", 0),
        "comptrace_indexed_rows": ct_meta.get("total_indexed_rows", 0),
    }


# ---------------------------------------------------------------------------
# Scan History & Analytics (WebsiteDesign Prexit dashboard + SQLite store)
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB = max(1, min(int(os.getenv("DOCAUTH_MAX_UPLOAD_MB", "50")), 200))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
_READ_CHUNK_BYTES = 1024 * 1024


def _clean_upload_name(name: Optional[str], fallback: str = "upload.png") -> str:
    cleaned = Path(name or fallback).name
    cleaned = "".join(ch for ch in cleaned if ord(ch) >= 32 and ch not in {"/", "\\"})
    return cleaned[:200] or fallback


async def _read_upload_limited(upload: UploadFile, fallback: str = "upload.png") -> tuple[bytes, str]:
    """Read UploadFile in 1 MB chunks so oversized uploads return HTTP 413 without exhausting RAM."""
    fname = _clean_upload_name(upload.filename, fallback)
    buf = bytearray()
    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{fname}' exceeds the {MAX_UPLOAD_MB} MB upload limit.",
            )
    if not buf:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{fname}' is empty.")
    return bytes(buf), fname


@app.get("/api/scans")
def get_scans(limit: int = 50, module: Optional[str] = None) -> Dict[str, Any]:
    safe_limit = max(1, min(int(limit), 500))
    return {
        "scans": store.list_scans(limit=safe_limit, module=module),
        "analytics": store.get_analytics(),
    }


@app.delete("/api/scans")
def clear_scans(x_admin_token: Optional[str] = Header(default=None)) -> Dict[str, str]:
    admin_token = os.getenv("DOCAUTH_ADMIN_TOKEN", "").strip()
    if admin_token and not hmac.compare_digest(x_admin_token or "", admin_token):
        raise HTTPException(status_code=401, detail="Valid X-Admin-Token required to clear scan ledger.")
    store.clear()
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Bundled Samples Catalog & File Serving
# ---------------------------------------------------------------------------
def _ensure_sample_docx() -> Path:
    if not DOCX_SAMPLE_PATH.exists():
        embed = COPY_MOVE_SAMPLES_DIR / "cheque22.png"
        build_sample_docx(DOCX_SAMPLE_PATH, embed_image_path=embed if embed.exists() else None)
    return DOCX_SAMPLE_PATH


async def _read_upload_or_sample(file: Optional[UploadFile], sample_name: Optional[str]) -> tuple[bytes, str]:
    if file is not None:
        return await _read_upload_limited(file, "upload.png")
    if sample_name:
        if sample_name == "sample_document.docx":
            p = _ensure_sample_docx()
            return p.read_bytes(), p.name
        if sample_name == COMPTRACE_SAMPLE_DEMO.name and COMPTRACE_SAMPLE_DEMO.exists():
            return COMPTRACE_SAMPLE_DEMO.read_bytes(), COMPTRACE_SAMPLE_DEMO.name
        p = _safe_child(COPY_MOVE_SAMPLES_DIR, sample_name)
        return p.read_bytes(), p.name
    raise HTTPException(status_code=400, detail="Provide an image or .docx file, or sample_name")


def _decode_visual_and_docx(raw: bytes, fname: str) -> tuple[bytes, Any, Dict[str, Any], Optional[Dict[str, Any]]]:
    if is_docx_bytes(raw, fname):
        try:
            parsed = analyze_docx_package(raw, fname)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        bgr = parsed["primary_bgr"]
        meta = {
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
            "format": "DOCX",
            "byte_size": len(raw),
            "has_exif": False,
            "info_keys": ["ooxml"],
        }
        return parsed["primary_bytes"], bgr, meta, parsed["docx_report"]
    try:
        bgr, meta = bytes_to_bgr(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or unreadable image '{fname}': {exc}") from exc
    return raw, bgr, meta, None


@app.get("/api/samples")
def list_all_samples() -> Dict[str, Any]:
    _ensure_sample_docx()
    cm_samples = []
    if COPY_MOVE_SAMPLES_DIR.exists():
        for p in sorted(COPY_MOVE_SAMPLES_DIR.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
                cm_samples.append(
                    {
                        "name": p.name,
                        "url": f"/api/samples/copy-move/{p.name}",
                    }
                )
    doc_samples = [
        {
            "name": DOCX_SAMPLE_PATH.name,
            "url": f"/api/samples/document/{DOCX_SAMPLE_PATH.name}",
            "kind": "docx",
        }
    ]
    ensure_demo_deepfake_videos()
    deepfake_samples = [
        {"name": DEEPFAKE_SAMPLE_REAL.name, "label": "Authentic Portrait Video", "url": f"/api/samples/deepfake/{DEEPFAKE_SAMPLE_REAL.name}"},
        {"name": DEEPFAKE_SAMPLE_FAKE.name, "label": "Simulated Face-Swap Video", "url": f"/api/samples/deepfake/{DEEPFAKE_SAMPLE_FAKE.name}"},
    ]
    cm_results = []
    if COPY_MOVE_RESULTS_DIR.exists():
        for p in sorted(COPY_MOVE_RESULTS_DIR.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                cm_results.append({"name": p.name, "url": f"/api/samples/copy-move-result/{p.name}"})

    design_mockups = []
    if WEBSITE_DESIGN_DIR.exists():
        for p in sorted(WEBSITE_DESIGN_DIR.iterdir()):
            if p.suffix.lower() in {".png", ".jpg"}:
                design_mockups.append({"name": p.name, "url": f"/api/samples/design/{p.name}"})

    comptrace_samples = []
    if COMPTRACE_SAMPLE_DEMO.exists():
        comptrace_samples.append(
            {
                "name": COMPTRACE_SAMPLE_DEMO.name,
                "label": "Spliced Scene Demo",
                "url": f"/api/samples/comptrace/{COMPTRACE_SAMPLE_DEMO.name}",
                "reference_url": f"/api/samples/comptrace/{COMPTRACE_SAMPLE_REF.name}" if COMPTRACE_SAMPLE_REF.exists() else None,
            }
        )

    return {
        "copy_move": cm_samples,
        "documents": doc_samples,
        "comptrace": comptrace_samples,
        "deepfake_videos": deepfake_samples,
        "copy_move_results": cm_results,
        "signature_writers": list_signature_writers(),
        "design_mockups": design_mockups,
    }


def _safe_child(directory: Path, *parts: str) -> Path:
    for part in parts:
        if not part or part in {".", ".."} or "/" in part or "\\" in part or "\x00" in part:
            raise HTTPException(status_code=403, detail="Invalid path")
    target = (directory.joinpath(*parts)).resolve()
    if directory.resolve() not in target.parents and target != directory.resolve():
        raise HTTPException(status_code=403, detail="Invalid path")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample not found")
    return target


@app.get("/api/samples/copy-move/{filename}")
def get_copy_move_sample(filename: str) -> FileResponse:
    return FileResponse(_safe_child(COPY_MOVE_SAMPLES_DIR, filename))


@app.get("/api/samples/document/{filename}")
def get_document_sample(filename: str) -> FileResponse:
    _ensure_sample_docx()
    return FileResponse(_safe_child(DOCX_SAMPLE_PATH.parent, filename))


@app.get("/api/samples/deepfake/{filename}")
def get_deepfake_sample(filename: str) -> FileResponse:
    ensure_demo_deepfake_videos()
    return FileResponse(_safe_child(DEEPFAKE_SAMPLE_REAL.parent, filename))


@app.get("/api/samples/comptrace/{filename}")
def get_comptrace_sample(filename: str) -> FileResponse:
    if filename not in {COMPTRACE_SAMPLE_DEMO.name, COMPTRACE_SAMPLE_REF.name}:
        raise HTTPException(status_code=404, detail="CompTrace sample not found")
    return FileResponse(_safe_child(COMPTRACE_SAMPLE_DEMO.parent, filename))


@app.get("/api/comptrace/meta")
def get_comptrace_meta() -> Dict[str, Any]:
    return get_comptrace_metadata_summary()


@app.get("/api/deepfake/architecture")
def get_deepfake_arch() -> FileResponse:
    if not DEEPFAKE_ARCH_IMAGE.exists():
        raise HTTPException(status_code=404, detail="Architecture diagram not found")
    return FileResponse(DEEPFAKE_ARCH_IMAGE)


@app.get("/api/deepfake/meta")
def get_deepfake_meta() -> Dict[str, Any]:
    return get_deepfake_metadata_summary()


@app.get("/api/samples/copy-move-result/{filename}")
def get_copy_move_result(filename: str) -> FileResponse:
    return FileResponse(_safe_child(COPY_MOVE_RESULTS_DIR, filename))


@app.get("/api/samples/design/{filename}")
def get_design_mockup(filename: str) -> FileResponse:
    return FileResponse(_safe_child(WEBSITE_DESIGN_DIR, filename))


@app.get("/api/samples/signature/{split}/{writer}/{filename}")
def get_signature_sample(split: str, writer: str, filename: str) -> FileResponse:
    if split not in {"test", "training"}:
        raise HTTPException(status_code=400, detail="Invalid split")
    return FileResponse(_safe_child(SIGNATURE_DATA_DIR, split, writer, filename))


@app.get("/api/artifacts/figure/{source}/{rel_path:path}")
def get_artifact_figure(source: str, rel_path: str) -> FileResponse:
    if source == "docverify":
        base = DOCVERIFY_ARTIFACTS_DIR / "figures"
    elif source == "doc_tampering":
        base = TAMPER_FIGURES_DIR
    else:
        raise HTTPException(status_code=404, detail="Unknown artifact source")
    return FileResponse(_safe_child(base, *Path(rel_path).parts))


# ---------------------------------------------------------------------------
# Module 1: Document Forensics (ELA + SRM + Edges + Wavelet + Validity Gate + Style Attribution)
# ---------------------------------------------------------------------------
@app.post("/api/forensics/analyze")
async def api_forensics_analyze(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    ela_quality: int = Form(95),
    ela_scale: float = Form(15.0),
    wavelet_name: str = Form("db1"),
    wavelet_level: int = Form(3),
    normalize_jpeg: bool = Form(False),
) -> Dict[str, Any]:
    raw, fname = await _read_upload_or_sample(file, sample_name)
    vis_bytes, bgr, meta, docx_report = _decode_visual_and_docx(raw, fname)

    safe_ela_q = max(1, min(int(ela_quality), 100))
    safe_ela_scale = max(0.5, min(float(ela_scale), 50.0))
    safe_wavelet = wavelet_name if wavelet_name in {"haar", "db1", "db2", "db4", "sym4"} else "db1"
    safe_wave_lvl = max(1, min(int(wavelet_level), 5))

    result = run_full_forensics(
        raw_bytes=vis_bytes,
        image_bgr=bgr,
        ela_quality=safe_ela_q,
        ela_scale=safe_ela_scale,
        wavelet_name=safe_wavelet,
        wavelet_level=safe_wave_lvl,
        normalize_jpeg=normalize_jpeg,
    )
    result["filename"] = fname
    result["meta"] = meta
    if docx_report is not None:
        result["docx_report"] = docx_report
        result["risk_score"] = round(max(float(result["risk_score"]), float(docx_report["ooxml_risk_score"])), 1)
        if docx_report["ooxml_risk_score"] >= 35.0 and result["verdict"] == "Authentic":
            result["verdict"] = "Suspicious"

    gate_label = (
        f"DOCX+{result['validity_gate']['verdict']}"
        if docx_report is not None
        else result["validity_gate"]["verdict"]
    )
    scan_id = store.record_scan(
        module="forensics",
        filename=fname,
        verdict=result["verdict"],
        risk_score=result["risk_score"],
        forensic_gate=gate_label,
        summary=f"ELA={result['ela_score']:.4f}, SRM={result['srm_mean']:.4f}, Tokens={result['attribution']['flagged_count']}/{result['attribution']['token_count']} flagged",
        details={
            "ela_score": result["ela_score"],
            "srm_mean": result["srm_mean"],
            "gate": result["validity_gate"]["verdict"],
            "quality_est": result["validity_gate"]["quality_est"],
            "blockiness": result["validity_gate"]["blockiness"],
            "flagged_tokens": result["attribution"]["flagged_count"],
            "docx_findings": len(docx_report["findings"]) if docx_report else 0,
        },
        thumbnail_url=make_thumbnail_data_url(bgr),
    )
    result["scan_id"] = scan_id
    return result


# ---------------------------------------------------------------------------
# Module 2: Copy-Move Forgery Detection
# ---------------------------------------------------------------------------
@app.post("/api/copy-move/detect")
async def api_copy_move_detect(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    nfeatures: int = Form(4000),
    min_distance: float = Form(32.0),
    min_cluster: int = Form(5),
) -> Dict[str, Any]:
    raw, fname = await _read_upload_or_sample(file, sample_name)
    _, bgr, meta, docx_report = _decode_visual_and_docx(raw, fname)

    safe_nfeatures = max(200, min(int(nfeatures), 8000))
    safe_min_dist = max(4.0, min(float(min_distance), 500.0))
    safe_min_cluster = max(2, min(int(min_cluster), 50))

    result = detect_copy_move_combined(
        bgr,
        nfeatures=safe_nfeatures,
        min_distance=safe_min_dist,
        min_cluster=safe_min_cluster,
    )
    result["filename"] = fname
    result["meta"] = meta
    if docx_report is not None:
        result["docx_report"] = docx_report

    scan_id = store.record_scan(
        module="copy-move",
        filename=fname,
        verdict=result["verdict"],
        risk_score=result["risk_score"],
        forensic_gate="DOCX+ORB+Cluster" if docx_report else "ORB+Cluster",
        summary=f"RANSAC inliers={result['orb_ransac']['inliers']}, Clusters={result['displacement_clustering']['num_clusters']} (peak={result['displacement_clustering']['peak_cluster_size']})",
        details={
            "orb_inliers": result["orb_ransac"]["inliers"],
            "clusters": result["displacement_clustering"]["num_clusters"],
            "peak_cluster": result["displacement_clustering"]["peak_cluster_size"],
        },
        thumbnail_url=make_thumbnail_data_url(bgr),
    )
    result["scan_id"] = scan_id
    return result


# ---------------------------------------------------------------------------
# Module 3: Signature Verification
# ---------------------------------------------------------------------------
@app.post("/api/signature/verify")
async def api_signature_verify(
    reference_file: Optional[UploadFile] = File(None),
    query_file: Optional[UploadFile] = File(None),
    reference_sample: Optional[str] = Form(None),
    query_sample: Optional[str] = Form(None),
    threshold: float = Form(0.72),
) -> Dict[str, Any]:
    if reference_file is not None:
        ref_raw, ref_name = await _read_upload_limited(reference_file, "reference.png")
    elif reference_sample:
        parts = reference_sample.split("/")
        if len(parts) != 3 or parts[0] not in {"test", "training"}:
            raise HTTPException(status_code=400, detail="Invalid reference_sample format")
        p = _safe_child(SIGNATURE_DATA_DIR, *parts)
        ref_raw = p.read_bytes()
        ref_name = reference_sample
    else:
        raise HTTPException(status_code=400, detail="Provide reference signature")

    if query_file is not None:
        qry_raw, qry_name = await _read_upload_limited(query_file, "query.png")
    elif query_sample:
        parts = query_sample.split("/")
        if len(parts) != 3 or parts[0] not in {"test", "training"}:
            raise HTTPException(status_code=400, detail="Invalid query_sample format")
        p = _safe_child(SIGNATURE_DATA_DIR, *parts)
        qry_raw = p.read_bytes()
        qry_name = query_sample
    else:
        raise HTTPException(status_code=400, detail="Provide query signature")

    safe_threshold = max(0.1, min(float(threshold), 0.99))
    _, ref_bgr, _, _ = _decode_visual_and_docx(ref_raw, ref_name)
    _, qry_bgr, _, _ = _decode_visual_and_docx(qry_raw, qry_name)
    result = verify_signatures(ref_bgr, qry_bgr, threshold=safe_threshold)
    result["reference_name"] = ref_name
    result["query_name"] = qry_name

    scan_id = store.record_scan(
        module="signature",
        filename=f"{Path(ref_name).name} vs {Path(qry_name).name}",
        verdict=result["verdict"],
        risk_score=result["forgery_risk"],
        forensic_gate="ResNet18+Ink",
        summary=f"Similarity={result['confidence']}%, DeepCos={result['metrics']['deep_cosine_similarity']}, IoU={result['metrics']['ink_overlap_iou']}",
        details=result["metrics"],
        thumbnail_url=make_thumbnail_data_url(qry_bgr),
    )
    result["scan_id"] = scan_id
    return result


# ---------------------------------------------------------------------------
# Module 4: AI-Generated Image Detector (VerifAI + SynthScope signals)
# ---------------------------------------------------------------------------
@app.post("/api/ai-detect/analyze")
async def api_ai_detect(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    include_cloud: bool = Form(True),
) -> Dict[str, Any]:
    raw, fname = await _read_upload_or_sample(file, sample_name)
    vis_bytes, bgr, meta, docx_report = _decode_visual_and_docx(raw, fname)

    result = run_ai_image_detection(vis_bytes, bgr, include_cloud=include_cloud)
    result["filename"] = fname
    result["meta"] = meta
    if docx_report is not None:
        result["docx_report"] = docx_report

    scan_id = store.record_scan(
        module="ai-detect",
        filename=fname,
        verdict=result["verdict_label"],
        risk_score=result["combinedAiScore"],
        forensic_gate=f"DOCX+{result['consensusLevel']}" if docx_report else f"VerifAI:{result['consensusLevel']}",
        summary=f"AI={result['combinedAiScore']}%, Real={result['combinedHumanScore']}%, VerifAI Metadata",
        details={
            "verdict": result["verdict"],
            "confidence": result["confidence"],
            "metadata": result["metadata"],
        },
        thumbnail_url=make_thumbnail_data_url(bgr),
    )
    result["scan_id"] = scan_id
    return result


# ---------------------------------------------------------------------------
# Module 5: DocVerify Synthetic Tamper & Perturbation Stress Lab
# ---------------------------------------------------------------------------
@app.post("/api/tamper-lab/synthesize")
async def api_tamper_synthesize(
    file: Optional[UploadFile] = File(None),
    seed: int = Form(42),
    manip_type: str = Form("text_replace"),
    jpeg_quality: int = Form(82),
) -> Dict[str, Any]:
    base_rgb = None
    safe_manip = manip_type if manip_type in {"text_replace", "copy_move", "splice", "erasure"} else "text_replace"
    safe_q = max(10, min(int(jpeg_quality), 100))
    fname = f"synth_{safe_manip}_{int(seed)}.jpg"
    if file is not None:
        raw, clean_name = await _read_upload_limited(file, "upload.png")
        _, bgr, _, _ = _decode_visual_and_docx(raw, clean_name)
        import cv2
        base_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fname = f"{clean_name}_{safe_manip}.jpg"

    res = generate_synthetic_tamper_sample(
        seed=int(seed),
        manip_type=safe_manip,
        final_jpeg_quality=safe_q,
        base_rgb=base_rgb,
    )
    res["filename"] = fname
    store.record_scan(
        module="tamper-lab",
        filename=fname,
        verdict="Synthesized",
        risk_score=round(min(100.0, res["region_area_pct"] * 12.0), 1),
        forensic_gate=f"JPEG q{safe_q}",
        summary=f"Synthetic {safe_manip}, tampered area={res['region_area_pct']}%, ELA={res['ela_score']:.4f}",
        details={"manip_type": safe_manip, "meta": res["meta"], "shortcut_probe": res["shortcut_probe"]},
        thumbnail_url=res.pop("thumbnail_url", None),
    )
    return res


@app.post("/api/tamper-lab/perturb")
async def api_tamper_perturb(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    perturbation: str = Form("print_scan"),
    params_json: str = Form("{}"),
) -> Dict[str, Any]:
    raw, fname = await _read_upload_or_sample(file, sample_name)
    vis_bytes, bgr, meta, docx_report = _decode_visual_and_docx(raw, fname)

    if len(params_json or "") > 4096:
        raise HTTPException(status_code=400, detail="params_json payload is too large.")
    try:
        parsed_params = json.loads(params_json) if params_json else {}
        params = parsed_params if isinstance(parsed_params, dict) else {}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid params_json: {exc}") from exc

    try:
        res = apply_perturbation_stress(vis_bytes, bgr, perturbation=perturbation, params=params)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    res["filename"] = fname
    res["meta"] = meta
    if docx_report is not None:
        res["docx_report"] = docx_report
    return res


# ---------------------------------------------------------------------------
# Module 7: Deepfake Video & Face Forensics (Deepfake_detection_using_deep_learning-master)
# ---------------------------------------------------------------------------
@app.post("/api/deepfake/analyze")
async def api_deepfake_analyze(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    sequence_length: int = Form(20),
) -> Dict[str, Any]:
    ensure_demo_deepfake_videos()
    if file is not None:
        raw, fname = await _read_upload_limited(file, "upload.mp4")
    elif sample_name:
        if sample_name not in {DEEPFAKE_SAMPLE_REAL.name, DEEPFAKE_SAMPLE_FAKE.name}:
            raise HTTPException(status_code=404, detail="Unknown deepfake sample")
        p = _safe_child(DEEPFAKE_SAMPLE_REAL.parent, sample_name)
        raw = p.read_bytes()
        fname = p.name
    else:
        raise HTTPException(status_code=400, detail="Provide a video/image file or sample_name")

    safe_seq = max(1, min(int(sequence_length), 120))
    try:
        result = analyze_deepfake(raw, filename=fname, sequence_length=safe_seq)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["filename"] = fname
    thumb_url = (result["visuals"].get("face_cropped_frames") or result["visuals"].get("preprocessed_frames") or [None])[0]
    scan_id = store.record_scan(
        module="deepfake",
        filename=fname,
        verdict=result["verdict_label"],
        risk_score=result["fake_probability"],
        forensic_gate=result["mode"].split(" ")[0],
        summary=f"Fake={result['fake_probability']}%, Faces={result['faces_detected']}/{result['sampled_frames']} frames",
        details={"metrics": result["metrics"], "media_kind": result["media_kind"], "fps": result["fps"]},
        thumbnail_url=thumb_url,
    )
    result["scan_id"] = scan_id
    return result


# ---------------------------------------------------------------------------
# Module 8: CompTrace-DCT (Compression Artifact & Splicing Localization)
# ---------------------------------------------------------------------------
@app.post("/api/comptrace/analyze")
async def api_comptrace_analyze(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    stream_mode: str = Form("full"),
    mask_threshold: float = Form(0.52),
) -> Dict[str, Any]:
    raw, fname = await _read_upload_or_sample(file, sample_name)
    vis_bytes, bgr, meta, docx_report = _decode_visual_and_docx(raw, fname)
    eff_stream = "dct_only" if stream_mode == "dct_only" else "full"

    result = analyze_comptrace(
        raw_bytes=vis_bytes,
        image_bgr=bgr,
        stream_mode=eff_stream,
        mask_threshold=mask_threshold,
    )
    result["filename"] = fname
    result["meta"] = meta
    if docx_report is not None:
        result["docx_report"] = docx_report

    gate = f"DOCX+{eff_stream}" if docx_report else f"DCT:{eff_stream}"
    scan_id = store.record_scan(
        module="comptrace",
        filename=fname,
        verdict=result["verdict"],
        risk_score=result["risk_score"],
        forensic_gate=gate,
        summary=(
            f"Area={result['tamper_area_pct']}%, GhostZ={result['metrics']['ghost_peak_z']}, "
            f"GridMismatch={result['metrics']['grid_mismatch_frac']}, Comb={result['metrics']['dct_comb_score']}"
        ),
        details={
            "stream_mode": eff_stream,
            "tamper_area_pct": result["tamper_area_pct"],
            "metrics": result["metrics"],
            "regions_found": len(result["detected_regions"]),
        },
        thumbnail_url=make_thumbnail_data_url(bgr),
    )
    result["scan_id"] = scan_id
    return result


# ---------------------------------------------------------------------------
# Module 6: Research Hub (SynthScope 46 Detectors, Leaderboards, 284 Papers, DocVerify Benchmarks)
# ---------------------------------------------------------------------------
@app.get("/api/research/overview")
def api_research_overview() -> JSONResponse:
    reg = load_synthscope_registry()
    bench = load_synthscope_benchmarks()
    papers = load_conference_papers()
    docverify = load_docverify_benchmarks()
    return JSONResponse(
        content={
            "synthscope": {
                "models": reg.get("models", []),
                "repro_full": reg.get("repro_full", {}),
                "submissions": bench.get("submissions", []),
                "generator_runs": bench.get("generator_runs", []),
            },
            "papers": papers,
            "docverify": docverify,
        }
    )


# Mount frontend static assets and SPA index
app.mount("/vendor", StaticFiles(directory=str(FRONTEND_DIR / "vendor")), name="vendor")
app.mount("/components", StaticFiles(directory=str(FRONTEND_DIR / "components")), name="components")


@app.get("/styles.css")
def serve_css() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "styles.css")


@app.get("/api.js")
def serve_api_js() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "api.js")


@app.get("/app.js")
def serve_app_js() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "app.js")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
