# MeiVerify — Unified Forensic & AI Authenticity Platform

**Live Deployment:** https://meiverify.up.railway.app

MeiVerify is a full-stack forensic & AI media authenticity workstation combining **7 specialized research repositories** behind a single FastAPI backend and zero-build React 18 Cyber HUD frontend.

---

## Demo Screenshots

### Command & Ledger (`#overview`)
![MeiVerify Command & Ledger](docs/screenshots/01_command_center.png)

### Splicing & DCT (`#comptrace` — CompTrace-DCT)
![MeiVerify Splicing & DCT](docs/screenshots/02_splicing_comptrace.png)

### Document Forensics (`#forensics`)
![MeiVerify Document Forensics](docs/screenshots/03_document_forensics.png)

### Deepfake Video & Face Forensics (`#deepfake`)
![MeiVerify Deepfake Video](docs/screenshots/04_deepfake_video.png)

### Models & Research (`#research`)
![MeiVerify Models & Research](docs/screenshots/05_models_research.png)

---

## Modules & Capabilities

| Module | Route | Core Capabilities |
|---|---|---|
| **Command & Ledger** | `#overview` | Persistent SQLite scan ledger (`Prexit`), KPI telemetry, SVG risk trend, module activity breakdown |
| **Document Forensics** | `#forensics` | Error Level Analysis (`ELA`), 3-kernel Fridrich `SRM` noise residuals, 2D `DWT` wavelets (`db1/db2/db4/sym4`, levels 1–5), 5 edge operators (`Canny`, `Sobel`, `Laplacian`, `Prewitt X/Y`), JPEG validity gate, typography stroke-width token outliers, and OOXML `.docx` forensics |
| **Splicing & DCT (`CompTrace`)** | `#comptrace` | Dual-stream `8×8 DCT` artifact tracing, JPEG `Y/CbCr` quantization table inspection, block-artifact grid phase mismatch, multi-quality JPEG ghost sweep, binary splice mask & candidate bounding boxes |
| **Copy-Move Forgery** | `#copy-move` | Dual-tier `ORB + RANSAC` homography matching + `(dx, dy)` displacement clustering + patch NCC verification |
| **Signature Verify** | `#signature` | `ResNet18` deep cosine embeddings + Otsu ink morphology (`Ink IoU`, `Hu Moments`, stroke width) with aligned ink overlap map |
| **AI Media Detector** | `#ai-detect` | `VerifAI` Metadata, EXIF, C2PA / SynthID / GenAI prompt marker & byte Shannon entropy analyzer |
| **Deepfake Video** | `#deepfake` | Haar multi-cascade face cropping, `ResNet18` temporal cosine jitter + 2nd-order acceleration, `SRM`/`NPR` face-boundary heatmaps, `ResNeXt50 + LSTM` architecture, and `23,186`-video dataset benchmarks |
| **Tamper & Stress Lab** | `#tamper-lab` | `docverify-main` procedural forgery synthesis (`text_replace`, `copy_move`, `splice`, `erasure`) + 9-family degradation stress simulator |
| **Models & Research** | `#research` | `SynthScope` 46-detector registry, leaderboards, `DocVerify` ablation figures, and searchable `284` conference papers |

---

## Repository Structure

```text
DocAuth-master/
├── Dockerfile                                    # Production container (CPU PyTorch + OpenCV 4.x headless)
├── railway.toml                                  # Railway deploy & healthcheck config
├── render.yaml                                   # Render Docker web service blueprint
├── unified-platform/
│   ├── run.py                                    # Single-command launcher (DOCAUTH_PORT / PORT)
│   ├── requirements.txt                          # Python dependencies
│   ├── .env.example                              # Environment variable template
│   ├── README.md                                 # Platform & API reference
│   ├── backend/
│   │   ├── main.py                               # FastAPI routes, static serving, upload validation
│   │   ├── config.py                             # Workspace paths
│   │   ├── store.py                              # SQLite ScanStore (data/scans.db)
│   │   ├── utils.py                              # EXIF-aware image decoding & encoding
│   │   └── engines/                              # Forensics, Copy-Move, Signature, AI, Deepfake, DOCX, Tamper Lab, Research
│   ├── frontend/
│   │   ├── index.html                            # Cyber HUD shell + inline SVG favicon
│   │   ├── styles.css                            # Cyber Dark HUD & Ice Lab Mode responsive CSS
│   │   ├── app.js                                # React 18 + HTM app with hash routing & mobile drawer
│   │   ├── api.js                                # REST client & verdict tone helpers
│   │   └── components/                           # Shared UI + 8 studio views
│   └── tests/
│       └── test_platform.py                      # End-to-end integration test suite
├── DocAuth-master/                               # ELA, DWT, ORB+RANSAC, SigComp signature dataset
├── Document-Tampering-Detection-main/            # JPEG gate, SRM residuals, typography attribution
├── docverify-main/                               # Synthetic tamper generator & perturbation stress ops
├── SynthScope-main/                              # 46-detector registry, benchmarks & 284 papers
├── Deepfake_detection_using_deep_learning-master/# ResNeXt50+LSTM architecture & metadata labels
└── CompTrace-DCT/                                # Dual-stream HRNet+DCT splicing architecture & split manifest
```

---

## Quick Start (Local)

```bash
cd unified-platform
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Open `http://127.0.0.1:8050` (or the printed LAN URL for mobile access).

### Run Tests

```bash
python unified-platform/tests/test_platform.py
```

---

## API Endpoints

- `GET /api/health` — Service health, LAN URL, detector/paper/dataset counts
- `GET /api/scans?limit=50&module=...` & `DELETE /api/scans` — Scan ledger & analytics
- `GET /api/samples` — Bundled document, copy-move, signature, and deepfake samples
- `POST /api/forensics/analyze` — Document ELA/SRM/DWT/Edges/Token + `.docx` analysis
- `POST /api/comptrace/analyze`, `GET /api/comptrace/meta` — CompTrace-DCT compression artifact & splicing localization
- `POST /api/copy-move/detect` — Copy-move forgery detection
- `POST /api/signature/verify` — Reference vs. query signature verification
- `POST /api/ai-detect/analyze` — VerifAI metadata, EXIF & C2PA analysis
- `POST /api/deepfake/analyze`, `GET /api/deepfake/meta`, `GET /api/deepfake/architecture` — Deepfake video/face forensics
- `POST /api/tamper-lab/synthesize`, `POST /api/tamper-lab/perturb` — Synthetic tamper & perturbation stress lab
- `GET /api/research/overview`, `GET /api/artifacts/figure/{source}/{rel_path}` — Research hub data & figures

---

## Deployment (Docker / Railway)

```bash
railway up --detach
```
