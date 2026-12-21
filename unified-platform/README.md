# MeiVerify — Unified Forensic & AI Authenticity Platform

Full-stack forensic & AI authenticity workstation uniting **7 research repositories** behind a single FastAPI backend and zero-build React 18 + HTM Cyber HUD frontend.

## Architecture & Tech Stack
- **Backend:** Python 3.10+, FastAPI, Uvicorn, OpenCV (`<5.0`), PyTorch + TorchVision (ResNet18 / ResNeXt50+LSTM), PyWavelets, Pillow, SciPy, scikit-learn, scikit-image, SQLite (`data/scans.db`).
- **Frontend:** Vendored React 18 (`react.production.min.js`, `react-dom.production.min.js`), `htm.umd.js`, vanilla ES modules (`app.js`, `api.js`, `components/*.js`), and custom CSS (`styles.css`) with hash routing (`#overview`, `#forensics`, `#comptrace`, `#copy-move`, `#signature`, `#ai-detect`, `#deepfake`, `#tamper-lab`, `#research`).

## Integrated Modules
1. **Command & Ledger (`OverviewStudio.js` + `store.py`)**: Persistent SQLite scan ledger, KPI telemetry, SVG risk trend, module activity breakdown, and 6-repository launcher.
2. **Document Forensics (`ForensicsStudio.js` + `forensics_engine.py` + `docx_engine.py`)**: ELA maps, 3-kernel Fridrich SRM noise residuals, 2D DWT wavelets, 5 edge operators, JPEG validity gate, typography stroke-width token outliers, and OOXML `.docx` forensics.
3. **Splicing & DCT Tracer (`CompTraceStudio.js` + `comptrace_engine.py`)**: Dual-stream JPEG quantization table inspection, 8×8 DCT anomaly & double-JPEG comb scoring, block-artifact grid phase mismatch, multi-quality JPEG ghost curve, and splicing localization masks.
4. **Copy-Move Forgery (`CopyMoveStudio.js` + `copy_move_engine.py`)**: ORB + RANSAC homography matching combined with `(dx, dy)` displacement clustering.
5. **Signature Verification (`SignatureStudio.js` + `signature_engine.py`)**: ResNet18 deep cosine embeddings + geometric ink morphology (`Ink IoU`, `Hu Moments`, stroke width) with aligned overlay.
6. **AI Media Detector (`AiDetectorStudio.js` + `ai_detector_engine.py`)**: VerifAI metadata, camera EXIF, C2PA / SynthID / GenAI prompt marker, and byte Shannon entropy analyzer.
7. **Deepfake Video & Face Forensics (`DeepfakeStudio.js` + `deepfake_engine.py`)**: Haar multi-cascade face cropping, ResNet18 temporal cosine jitter + 2nd-order acceleration, SRM/NPR face-boundary heatmaps, ResNeXt50+LSTM checkpoint support, and dataset benchmarks.
8. **Tamper & Stress Lab (`TamperLabStudio.js` + `tamper_lab_engine.py`)**: Procedural forgery synthesis (`text_replace`, `copy_move`, `splice`, `erasure`) and 9-family degradation stress testing (`docverify-main`).
9. **Models & Research (`ResearchHubStudio.js` + `research_hub.py`)**: SynthScope 46-detector registry, leaderboards, DocVerify ablation figures, and 284 conference papers.

## Database Schema (`data/scans.db`)
```sql
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    module TEXT NOT NULL,
    filename TEXT NOT NULL,
    verdict TEXT NOT NULL,
    risk_score REAL NOT NULL,
    forensic_gate TEXT,
    summary TEXT,
    details_json TEXT NOT NULL,
    thumbnail_url TEXT
);
```

## Installation & Local Execution
```bash
cd unified-platform
pip install -r requirements.txt
cp .env.example .env
python run.py
```
Open `http://127.0.0.1:8050` (or the printed LAN URL on mobile devices).

## Running Tests
```bash
python unified-platform/tests/test_platform.py
```

## API Endpoints
- `GET /api/health` — Service health, LAN URL, detector/paper/dataset counts
- `GET /api/scans?limit=50&module=...` & `DELETE /api/scans` — Scan history & analytics
- `GET /api/samples` — Bundled document, copy-move, signature, and deepfake samples
- `POST /api/forensics/analyze` — Document ELA/SRM/DWT/Edges/Token + DOCX analysis
- `POST /api/comptrace/analyze`, `GET /api/comptrace/meta` — CompTrace-DCT compression artifact & splicing localization
- `POST /api/copy-move/detect` — Copy-move forgery detection
- `POST /api/signature/verify` — Reference vs. query signature verification
- `POST /api/ai-detect/analyze` — VerifAI metadata, EXIF & C2PA analysis
- `POST /api/deepfake/analyze`, `GET /api/deepfake/meta`, `GET /api/deepfake/architecture` — Deepfake video/face forensics
- `POST /api/tamper-lab/synthesize`, `POST /api/tamper-lab/perturb` — Synthetic tamper & perturbation stress lab
- `GET /api/research/overview`, `GET /api/artifacts/figure/{source}/{rel_path}` — Research hub data & figures

## Production Deployment (Docker / Railway)
Deploy from the workspace root (`c:\Users\NEW\Downloads\DocAuth-master`) using the included `Dockerfile` and `railway.toml`:
```bash
railway up --detach
```
