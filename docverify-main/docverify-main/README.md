# DocVerify

Research-grade **document authenticity detection** + gated structured field extraction.

Given a photo/scan of an ID, invoice, or form, the system answers:

1. **Is this authentic, or has the image been tampered with?** Image-level score + pixel mask.
2. **If authentic, what does it say?** Structured JSON (VLM path; Phase 4).

```
image --> [A] Tamper Detector --> score + mask
                 |
                 |-- score >= tau --> REJECT (return mask, no extraction)
                 |
                 +-- score <  tau --> [B] VLM Field Extractor --> JSON fields
```

`tau` is chosen on **validation** for a target false-positive rate (default **FPR <= 1%**), not 0.5.

## Headline results (seed 42, profile `t4`)

Measured by scripts in this repo -- see [`RESULTS.md`](RESULTS.md) and [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md).

### Detector (clean test)

| Model | Image AUC | Image AP | Pixel IoU | Pixel F1 |
|-------|----------:|---------:|----------:|---------:|
| Scratch ResNet-50 (cls only) | 0.602 | 0.641 | -- | -- |
| Pretrained ResNet-50 (cls only) | 0.362* | 0.566 | -- | -- |
| RGB-only Swin-T + FPN | 0.969 | 0.973 | 0.611 | 0.725 |
| **Dual-stream (RGB + noise)** | **0.972** | **0.978** | **0.657** | **0.761** |

\* Polarity-inverted; oriented ~0.64. Classification-only baselines stay weak under the crop-at-native-res protocol.

- Compression-metadata **shortcut probe AUC 0.54** (pass) -- synthetic data does not leak double-JPEG labels.
- Noise stream ablation (clean): **+3.6 pp pixel-F1**, **+0.35 pp AUC** over RGB-only.

### Robustness (Phase 3, full test set)

| Model | Clean AUC | Worst-case AUC | Gap | Worst op |
|-------|----------:|---------------:|----:|----------|
| RGB-only Swin | 0.969 | 0.354 | 0.615 | print-scan |
| **Dual-stream** | **0.972** | **0.504** | **0.469** | print-scan |

Operational takeaway: report **clean AUC, worst-case AUC, and the gap** -- not clean alone.

## Design highlights

- **No full-image 224 resize as the main path** -- train on 384x384 crops at native resolution; inference will tile (Phase 5).
- **Dual-stream detector**: pretrained hierarchical RGB backbone + noise stream (fixed SRM + Bayar constrained conv) + FPN localization + top-k image score.
- **Synthetic tampers** with matched whole-image JPEG recompression (copy-move, splice, text replace, erasure).
- **Document-ID splits** (zero source-document overlap across train/val/test).
- **Baselines before the good model** -- scratch CNN, pretrained CNN, RGB-only, dual-stream.
- **Robustness harness** (config-driven, test-time only) with degradation curves and failure mining.

## Quick start

```bash
git clone https://github.com/titoatwork/docverify.git
cd docverify
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e .
# CUDA (this project used torch 2.6.0+cu124 on Python 3.13 / RTX 3050):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
copy .env.example .env   # optional: HF_TOKEN, WANDB_API_KEY
python scripts/env_check.py
python -m pytest tests/ -q
```

### Data + train + robustness

```bash
# Build synthetic dataset (procedural docs + tampers)
python scripts/prepare_data.py --profile t4

# Train all four detectors (long on 6GB GPU)
python scripts/train_all_detectors.py --profile t4 --epochs 12

# Or RGB-only + dual-stream after baselines exist
python scripts/train_seg_models.py --profile t4 --epochs 12

# Robustness matrix + plots + failure draft
python -m docverify.eval.robustness --profile t4 --skip-adv
python -m docverify.eval.plot_robustness
python -m docverify.eval.failure_analysis --experiment dual_stream --profile t4
```

### Make targets

| Target | Purpose |
|--------|---------|
| `make env-check` | GPU / VRAM / torch smoke test |
| `make data` | Prepare datasets |
| `make train-detector` | Train dual-stream |
| `make eval-robustness` | Harness + plots + failure analysis |
| `make train-vlm` | QLoRA extraction (Phase 4 stub) |
| `make serve` | FastAPI (Phase 5 stub) |
| `make test` | pytest |

Windows without Make: use the `python scripts/...` / `python -m docverify...` commands above.

## Project layout

```
docverify/
├── configs/          # profiles, detector, vlm, robustness
├── src/docverify/     # data, models, train, eval, vlm, serve, utils
├── scripts/          # thin CLIs
├── tests/
├── artifacts/        # gitignored checkpoints; tracked figures + metric tables
├── RESULTS.md        # measured tables only
└── FAILURE_ANALYSIS.md
```

## Compute profile

Default **`t4`**: Swin-T, 384px crops, subset data -- fits **RTX 3050 6GB**.  
Override: `DOCVERIFY_PROFILE=midrange|a100`.

## Secrets

Never commit credentials. See `.env.example`.

| Variable | Fallback |
|----------|----------|
| `HF_TOKEN` | Anonymous HF downloads |
| `WANDB_API_KEY` | Local CSV + TensorBoard |
| Kaggle | Manual CASIA under `data/raw/casia2` |

## Status

| Phase | Status |
|-------|--------|
| 0 Scaffold | Done |
| 1 Data + shortcut probe | Done |
| 2 Detector baselines + dual-stream | Done |
| 3 Robustness + failure analysis | Done |
| 3.5 ELA / recompression-aware retrain | Next |
| 4 VLM field extraction | Planned |
| 5 Pipeline + latency | Planned |
| 6 Final write-up polish | Partial (README/RESULTS current through Phase 3) |

## License

Code: MIT. Dataset licenses (CASIA, CORD, SROIE, FUNSD, etc.) apply to any external data you download yourself.
