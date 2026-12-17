"""End-to-end tests for unified DocAuth Studio engines and live FastAPI endpoints."""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from pathlib import Path

from PIL import Image
import requests
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app, store  # noqa: E402


def _run_against_url(base_url: str) -> None:
    r = requests.get(f"{base_url}/api/health", timeout=10)
    assert r.status_code == 200, r.text
    health = r.json()
    assert health["status"] == "ok"
    assert health["registered_detectors"] == 46
    assert health["conference_papers"] == 284

    s = requests.get(f"{base_url}/api/samples", timeout=10)
    assert s.status_code == 200
    samples = s.json()
    assert len(samples["copy_move"]) >= 2
    assert len(samples["signature_writers"]) >= 3

    r_for = requests.post(
        f"{base_url}/api/forensics/analyze",
        data={"sample_name": "cheque22.png", "ela_quality": "92"},
        timeout=30,
    )
    assert r_for.status_code == 200, r_for.text
    fres = r_for.json()
    assert fres["verdict"] in {"Authentic", "Suspicious", "Forged"}
    assert fres["validity_gate"]["verdict"] in {"FORENSIC-OK", "LIMITED-JPEG", "VISUAL-ONLY"}
    assert "ela_overlay" in fres["visuals"]
    assert "srm_combined" in fres["visuals"]
    assert "wavelet_heatmap" in fres["visuals"]

    r_cm = requests.post(
        f"{base_url}/api/copy-move/detect",
        data={"sample_name": "Test-2.png"},
        timeout=30,
    )
    assert r_cm.status_code == 200, r_cm.text
    cres = r_cm.json()
    assert cres["verdict"] in {"Authentic", "Suspicious", "Forged"}
    assert cres["displacement_clustering"]["num_clusters"] >= 1
    assert "match_vectors" in cres["visuals"]

    r_gen = requests.post(
        f"{base_url}/api/signature/verify",
        data={"reference_sample": "test/021/genuine-01.png", "query_sample": "test/021/genuine-02.png"},
        timeout=30,
    )
    r_fok = requests.post(
        f"{base_url}/api/signature/verify",
        data={"reference_sample": "test/021/genuine-01.png", "query_sample": "test/021/forged-01.png"},
        timeout=30,
    )
    assert r_gen.status_code == 200 and r_fok.status_code == 200
    assert r_gen.json()["confidence"] > r_fok.json()["confidence"], (r_gen.json(), r_fok.json())

    r_ai = requests.post(
        f"{base_url}/api/ai-detect/analyze",
        data={"sample_name": "cheque22.png"},
        timeout=30,
    )
    assert r_ai.status_code == 200, r_ai.text
    assert r_ai.json()["verdict"] == "human", r_ai.json()
    assert "original" in r_ai.json()["visuals"]
    assert len(r_ai.json()["models"]) == 1, r_ai.json()["models"]
    assert r_ai.json()["models"][0]["modelId"] == "local/metadata-entropy", r_ai.json()["models"]

    # Verify C2PA / AI metadata marker detection works in local analyzer
    from PIL import PngImagePlugin
    ai_png_buf = io.BytesIO()
    meta_info = PngImagePlugin.PngInfo()
    meta_info.add_text("parameters", "a mountain sunset\nSteps: 28, Sampler: DPM++ 2M Karras, Model: SDXL")
    Image.new("RGB", (256, 256), (90, 120, 160)).save(ai_png_buf, "PNG", pnginfo=meta_info)
    ai_png_buf.seek(0)
    r_ai_meta = requests.post(
        f"{base_url}/api/ai-detect/analyze",
        files={"file": ("sdxl_sample.png", ai_png_buf, "image/png")},
        data={"include_cloud": "true"},
        timeout=40,
    )
    assert r_ai_meta.status_code == 200, r_ai_meta.text
    assert r_ai_meta.json()["metadata"]["explicit_ai_marker"] is True
    assert r_ai_meta.json()["verdict"] == "ai", r_ai_meta.json()

    r_syn = requests.post(
        f"{base_url}/api/tamper-lab/synthesize",
        data={"seed": "7", "manip_type": "text_replace"},
        timeout=30,
    )
    assert r_syn.status_code == 200, r_syn.text
    assert r_syn.json()["manip_type"] == "text_replace"
    assert "tampered" in r_syn.json()["visuals"]

    r_pert = requests.post(
        f"{base_url}/api/tamper-lab/perturb",
        data={"sample_name": "cheque22.png", "perturbation": "print_scan", "params_json": '{"rotation_deg": 2.0}'},
        timeout=30,
    )
    assert r_pert.status_code == 200, r_pert.text
    assert "after" in r_pert.json()

    r_res = requests.get(f"{base_url}/api/research/overview", timeout=15)
    assert r_res.status_code == 200, r_res.text
    rdata = r_res.json()
    assert len(rdata["synthscope"]["models"]) == 46
    assert len(rdata["papers"]["papers"]) == 284
    assert len(rdata["docverify"]["figures"]) > 0

    for static_path in ("/", "/app.js", "/styles.css", "/api.js"):
        sr = requests.get(f"{base_url}{static_path}", timeout=10)
        assert sr.status_code == 200, static_path

    r_scans = requests.get(f"{base_url}/api/scans", timeout=10)
    assert r_scans.status_code == 200
    assert r_scans.json()["analytics"]["total_scanned"] >= 5

    # Original natural photo false-positive guard (q74 JPEG & PNG)
    import numpy as np
    yy, xx = np.mgrid[0:480, 0:640]
    rng = np.random.default_rng(99)
    photo = np.zeros((480, 640, 3), dtype=np.float32)
    photo[:, :, 0] = 115 + 45 * np.sin(xx / 120.0) + 25 * np.cos(yy / 90.0)
    photo[:, :, 1] = 135 + 40 * np.cos(xx / 140.0) + 30 * np.sin(yy / 110.0)
    photo[:, :, 2] = 95 + 35 * np.sin((xx + yy) / 160.0)
    photo = np.clip(photo + rng.normal(0, 3.5, photo.shape), 0, 255).astype(np.uint8)
    for fmt, q in [("JPEG", 74), ("PNG", 95)]:
        buf = io.BytesIO()
        if fmt == "JPEG":
            Image.fromarray(photo).save(buf, "JPEG", quality=q)
        else:
            Image.fromarray(photo).save(buf, "PNG")
        buf.seek(0)
        rf = requests.post(
            f"{base_url}/api/forensics/analyze",
            files={"file": (f"orig.{fmt.lower()}", buf, f"image/{fmt.lower()}")},
            timeout=30,
        )
        assert rf.status_code == 200, rf.text
        assert rf.json()["verdict"] == "Authentic", f"{fmt} false positive: {rf.json()}"
        buf.seek(0)
        rc = requests.post(
            f"{base_url}/api/copy-move/detect",
            files={"file": (f"orig.{fmt.lower()}", buf, f"image/{fmt.lower()}")},
            timeout=30,
        )
        assert rc.status_code == 200, rc.text
        assert rc.json()["verdict"] == "Authentic", f"{fmt} copy-move false positive: {rc.json()}"
        if fmt == "JPEG":
            buf.seek(0)
            rai = requests.post(
                f"{base_url}/api/ai-detect/analyze",
                files={"file": (f"orig.{fmt.lower()}", buf, f"image/{fmt.lower()}")},
                data={"include_cloud": "false"},
                timeout=30,
            )
            assert rai.status_code == 200, rai.text
            assert rai.json()["verdict"] == "human", f"{fmt} AI detector false positive: {rai.json()}"

    # Deepfake Video & Face Forensics tests
    r_df_meta = requests.get(f"{base_url}/api/deepfake/meta", timeout=10)
    assert r_df_meta.status_code == 200
    assert r_df_meta.json()["dataset_labels_total"] > 20000
    assert requests.get(f"{base_url}/api/deepfake/architecture", timeout=10).status_code == 200

    r_df_real = requests.post(
        f"{base_url}/api/deepfake/analyze",
        data={"sample_name": "sample_face_authentic.mp4", "sequence_length": "10"},
        timeout=30,
    )
    r_df_fake = requests.post(
        f"{base_url}/api/deepfake/analyze",
        data={"sample_name": "sample_face_deepfake_sim.mp4", "sequence_length": "10"},
        timeout=30,
    )
    assert r_df_real.status_code == 200, r_df_real.text
    assert r_df_fake.status_code == 200, r_df_fake.text
    df_real = r_df_real.json()
    df_fake = r_df_fake.json()
    assert df_real["faces_detected"] >= 5, df_real
    assert df_fake["faces_detected"] >= 5, df_fake
    assert df_fake["fake_probability"] > df_real["fake_probability"], (df_real, df_fake)

    # Also test EXIF-rotated face image upload
    from backend.engines.deepfake_engine import _draw_synthetic_face
    face_bgr = np.full((360, 448, 3), 80, dtype=np.uint8)
    _draw_synthetic_face(face_bgr, 224, 170, rx=72, ry=92)
    face_pil = Image.fromarray(face_bgr[:, :, ::-1]).rotate(90, expand=True)
    ex = face_pil.getexif()
    ex[274] = 8  # Rotate 270 CW / 90 CCW on view -> upright face
    face_buf = io.BytesIO()
    face_pil.save(face_buf, "JPEG", exif=ex)
    face_buf.seek(0)
    r_df_img = requests.post(
        f"{base_url}/api/deepfake/analyze",
        files={"file": ("selfie.jpg", face_buf, "image/jpeg")},
        data={"sequence_length": "10"},
        timeout=30,
    )
    assert r_df_img.status_code == 200, r_df_img.text
    assert r_df_img.json()["faces_detected"] == 1, r_df_img.json()

    # DOCX tests: (1) bundled sample_document.docx, (2) uploaded text-only .docx
    r_docx_sample = requests.post(
        f"{base_url}/api/forensics/analyze",
        data={"sample_name": "sample_document.docx"},
        timeout=30,
    )
    assert r_docx_sample.status_code == 200, r_docx_sample.text
    dres = r_docx_sample.json()
    assert dres["meta"]["format"] == "DOCX"
    assert "docx_report" in dres
    assert dres["docx_report"]["structure"]["tracked_insertions"] >= 1
    assert dres["docx_report"]["structure"]["embedded_image_count"] >= 1
    assert dres["docx_report"]["ooxml_risk_score"] > 0

    from backend.engines.docx_engine import build_sample_docx
    tmp_docx = ROOT / "data" / "samples" / "_test_text_only.docx"
    build_sample_docx(tmp_docx, embed_image_path=None)
    try:
        with open(tmp_docx, "rb") as fh:
            r_docx_up = requests.post(
                f"{base_url}/api/ai-detect/analyze",
                files={"file": ("test_text_only.docx", fh, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
                timeout=30,
            )
        assert r_docx_up.status_code == 200, r_docx_up.text
        up_json = r_docx_up.json()
        assert up_json["docx_report"]["primary_visual_source"] == "rendered_sheet"
        assert up_json["docx_report"]["rendered_sheet_url"].startswith("data:image/png;base64,")
    finally:
        if tmp_docx.exists():
            tmp_docx.unlink()


def main() -> None:
    port = int(os.getenv("DOCAUTH_TEST_PORT", "8019"))
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(40):
        try:
            if requests.get(f"{base_url}/api/health", timeout=1).ok:
                break
        except Exception:
            time.sleep(0.25)
    try:
        _run_against_url(base_url)
        print("ALL PLATFORM INTEGRATION TESTS PASSED")
    finally:
        server.should_exit = True
        store.clear()


if __name__ == "__main__":
    main()
