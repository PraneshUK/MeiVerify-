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
    assert health["comptrace_indexed_rows"] > 1_000_000

    s = requests.get(f"{base_url}/api/samples", timeout=10)
    assert s.status_code == 200
    samples = s.json()
    assert len(samples["copy_move"]) >= 2
    assert len(samples["signature_writers"]) >= 3
    assert len(samples["comptrace"]) >= 1

    # CompTrace-DCT metadata & splicing detection tests
    r_ct_meta = requests.get(f"{base_url}/api/comptrace/meta", timeout=10)
    assert r_ct_meta.status_code == 200, r_ct_meta.text
    assert r_ct_meta.json()["total_indexed_rows"] > 1_000_000

    r_ct_demo = requests.post(
        f"{base_url}/api/comptrace/analyze",
        data={"sample_name": "comptrace_spliced_demo.jpg", "stream_mode": "full"},
        timeout=30,
    )
    assert r_ct_demo.status_code == 200, r_ct_demo.text
    ct_demo = r_ct_demo.json()
    assert ct_demo["verdict"] in {"Authentic", "Suspicious", "Forged"}
    assert "localization_overlay" in ct_demo["visuals"]
    assert "jpeg_ghost" in ct_demo["visuals"]
    assert "dct_anomaly" in ct_demo["visuals"]
    assert ct_demo["qtables"]["is_jpeg"] is True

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

        buf.seek(0)
        rct = requests.post(
            f"{base_url}/api/comptrace/analyze",
            files={"file": (f"orig.{fmt.lower()}", buf, f"image/{fmt.lower()}")},
            timeout=30,
        )
        assert rct.status_code == 200, rct.text
        assert rct.json()["verdict"] == "Authentic", f"{fmt} CompTrace false positive: {rct.json()}"

    # Synthetic JPEG quality-mismatch splice must score higher than clean photo
    spliced_arr = photo.copy()
    patch_buf = io.BytesIO()
    patch = photo[120:300, 180:400].copy()
    patch = np.clip(patch.astype(np.float32) * 0.8 + rng.normal(0, 10.0, patch.shape), 0, 255).astype(np.uint8)
    Image.fromarray(patch).save(patch_buf, "JPEG", quality=45)
    patch_buf.seek(0)
    spliced_arr[123:303, 185:405] = np.asarray(Image.open(patch_buf).convert("RGB"))
    sp_buf = io.BytesIO()
    Image.fromarray(spliced_arr).save(sp_buf, "JPEG", quality=92)
    sp_buf.seek(0)
    r_ct_sp = requests.post(
        f"{base_url}/api/comptrace/analyze",
        files={"file": ("spliced_test.jpg", sp_buf, "image/jpeg")},
        timeout=30,
    )
    assert r_ct_sp.status_code == 200, r_ct_sp.text
    assert r_ct_sp.json()["risk_score"] >= 30.0, f"Missed splice: {r_ct_sp.json()['risk_score']} {r_ct_sp.json()['metrics']}"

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

    # Security hardening & bug-fix regression checks
    r_sec = requests.get(f"{base_url}/", timeout=10)
    assert r_sec.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_sec.headers.get("X-Frame-Options") == "DENY"
    assert "default-src 'self'" in (r_sec.headers.get("Content-Security-Policy") or "")
    assert r_sec.headers.get("Access-Control-Allow-Origin") != "*"

    # Path traversal guards
    assert requests.post(
        f"{base_url}/api/signature/verify",
        data={"reference_sample": "test/../021/genuine-01.png", "query_sample": "test/021/genuine-02.png"},
        timeout=10,
    ).status_code in {400, 403, 404}
    assert requests.get(f"{base_url}/api/artifacts/figure/docverify/../../backend/main.py", timeout=10).status_code in {400, 403, 404}

    # Invalid perturbation & oversized params_json return 400 (not 500)
    assert requests.post(
        f"{base_url}/api/tamper-lab/perturb",
        data={"sample_name": "cheque22.png", "perturbation": "not_real_op"},
        timeout=10,
    ).status_code == 400
    assert requests.post(
        f"{base_url}/api/tamper-lab/perturb",
        data={"sample_name": "cheque22.png", "perturbation": "print_scan", "params_json": "{" + " " * 5000 + "}"},
        timeout=10,
    ).status_code == 400

    # Empty upload rejection on newly guarded endpoints
    assert requests.post(
        f"{base_url}/api/deepfake/analyze",
        files={"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")},
        timeout=10,
    ).status_code == 400
    assert requests.post(
        f"{base_url}/api/signature/verify",
        files={
            "reference_file": ("empty1.png", io.BytesIO(b""), "image/png"),
            "query_file": ("empty2.png", io.BytesIO(b""), "image/png"),
        },
        timeout=10,
    ).status_code == 400

    # Substring false-positive fix: "dallas" must not trigger "dall" -> DALL-E marker
    clean_png_buf = io.BytesIO()
    dallas_info = PngImagePlugin.PngInfo()
    dallas_info.add_text("Location", "Dallas, Texas - photo by John")
    Image.new("RGB", (256, 256), (120, 140, 160)).save(clean_png_buf, "PNG", pnginfo=dallas_info)
    clean_png_buf.seek(0)
    r_dallas = requests.post(
        f"{base_url}/api/ai-detect/analyze",
        files={"file": ("dallas_photo.png", clean_png_buf, "image/png")},
        timeout=20,
    )
    assert r_dallas.status_code == 200
    assert r_dallas.json()["metadata"]["explicit_ai_marker"] is False, r_dallas.json()

    # Optional DOCAUTH_ADMIN_TOKEN protects DELETE /api/scans
    prev_tok = os.environ.get("DOCAUTH_ADMIN_TOKEN")
    os.environ["DOCAUTH_ADMIN_TOKEN"] = "test-secret-token"
    try:
        assert requests.delete(f"{base_url}/api/scans", timeout=10).status_code == 401
        assert requests.delete(f"{base_url}/api/scans", headers={"X-Admin-Token": "wrong"}, timeout=10).status_code == 401
    finally:
        if prev_tok is None:
            os.environ.pop("DOCAUTH_ADMIN_TOKEN", None)
        else:
            os.environ["DOCAUTH_ADMIN_TOKEN"] = prev_tok

    # Extreme numeric params clamped cleanly without HTTP 500
    assert requests.post(
        f"{base_url}/api/forensics/analyze",
        data={"sample_name": "cheque22.png", "ela_quality": "999", "ela_scale": "-5", "wavelet_level": "99", "wavelet_name": "bad"},
        timeout=30,
    ).status_code == 200
    assert requests.post(
        f"{base_url}/api/copy-move/detect",
        data={"sample_name": "cheque22.png", "nfeatures": "9999999", "min_cluster": "0"},
        timeout=30,
    ).status_code == 200

    # DOCX unsafe member path rejected cleanly with HTTP 400
    import zipfile as _zf
    bad_docx = io.BytesIO()
    with _zf.ZipFile(bad_docx, "w") as z:
        z.writestr("word/document.xml", "<w:document/>")
        z.writestr("../evil.txt", "pwned")
    bad_docx.seek(0)
    assert requests.post(
        f"{base_url}/api/forensics/analyze",
        files={"file": ("evil.docx", bad_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        timeout=15,
    ).status_code == 400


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
