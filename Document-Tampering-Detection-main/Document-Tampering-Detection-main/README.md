# Document Tampering Localization

Detects tampering in JPEG documents (degrees, marksheets, payslips, offer
letters, certificates) and localizes it down to the exact word or character.
Given a single JPEG, it outputs a per-pixel tampering mask, an annotated
overlay, and a JSON report naming the tampered tokens ("Net Payable 173229 was
edited"). Design rationale and full results live in
[docs/technical_plan.md](docs/technical_plan.md).

The repo ships code, split/label manifests, training and evaluation logs
(`logs/`, the evidence behind every number in the docs), and the docs with
figures. The document images and trained weights are not included: bring your
own data (format below) and train with one command, or drop compatible
`.pth` weights into `checkpoints/`.

## Architecture

Three stages:

| Stage | File | What it does |
|---|---|---|
| A. Forensic features | `forensics.py` | Builds a 7-channel input: RGB + ELA (JPEG recompression residual) + 3 SRM noise-residual channels. No training needed. |
| B. Localization | `model.py`, `train.py` | U-Net with a ResNet encoder outputs a per-pixel tampering probability mask. Trained on polygon masks with BCE + Dice. |
| C. Attribution | `attribution.py` | Overlays the mask on OCR word boxes (EasyOCR by default, CRAFT/PaddleOCR pluggable) and flags the exact tampered tokens. |

`infer.py` runs all three end to end. Supporting tools: `make_real_dataset.py`
and `make_synth_dataset.py` build training labels, `check_forensic_validity.py`
gates new datasets, `convert_annotations.py` imports YOLO/COCO/mask labels,
`evaluate.py` scores and tunes the pipeline, `make_forgery_detector_splits.py`
prepares leakage-free splits for the optional YOLO visual detector.

This replaced a ResNet binary classifier visualized with Grad-CAM. Grad-CAM
works at the last conv layer (7x7 cells on a 224px input), explains a
classification rather than locating edited pixels, and was never trained with
pixel supervision, so it cannot do character-level localization. See the
technical plan for the full argument.

## Current results

Measured on held-out data; full tables and figures in
[docs/technical_plan.md](docs/technical_plan.md).

- **Real-document model** (`checkpoints/tamper_seg_real_rerun.pth`): pixel F1
  0.915 and token precision/recall 1.000/1.000 on the 44-image val split
  (22 images with tampered regions) across all four doctypes. Per-image pixel
  IoU: median 0.844, range 0.78 to 0.91.
- **Combined model** (`checkpoints/tamper_seg_combined.pth`): adds the d1
  certificate dataset. Keeps the first dataset at pixel F1 0.90 to 0.94 and
  token F1 1.000; on d1 certificates it reaches pixel F1 0.914 on the test
  split and 0.681 on val, where the real-only model scores exactly 0.000 (d1
  is re-encoded, so only the RGB stream carries signal there). Each d1 split
  covers only 2 unique source pages, so those numbers are coarse.
- **Visual detector** (`runs/detect/runs_forgery_detector/yolov8n_combined`):
  YOLOv8n fake/true field detector. d1 test mAP50 0.700 (0.985 on `fake`);
  first-dataset val mAP50 0.995. Fused into inference with `--detector`.

Caveat: the val sets are small (22 to 48 GT images) and within-template. A
leave-one-doctype-out probe scores 0.000 pixel F1 on an unseen template
family (see the technical plan, 5.7): plan on retraining with examples of a
new document type, not on transfer.

## Install

```bash
pip install -r requirements.txt
# OCR backend for Stage C (word boxes + text):
pip install easyocr
# only if you use the YOLO visual detector:
pip install ultralytics
```

CUDA is used automatically by `train.py`, `infer.py`, and `evaluate.py`, for
both the segmentation net and EasyOCR. If they contend for VRAM on a small
card, pass `--ocr_cpu` or cap resolution with `--max_side`.

**AMP caveat:** mixed precision is on by default on CUDA but produced NaN
train loss from epoch 1 on a GTX 1660 Ti (torch 2.13+cu130). If `train_loss`
is NaN immediately, pass `--no_amp`.

Sanity check without any data: `python run_tests.py` runs every module's
self-test and exits non-zero on failure.

## Prepare data

Stage B trains from a Tianchi-format CSV: columns `Path, Polygon`, where
`Polygon` is a list of polygons outlining tampered regions (`[]` for genuine
images). An optional `Doctype` column feeds the per-doctype eval breakdown.

**Primary path: diff real tampered/authentic pairs.**

```bash
python make_real_dataset.py --root Data/train --accept_ocr_diff
```

Expects `authentic/<doctype>_auth_<i>.jpg` and `tampered/<doctype>_tamp_<i>.jpg`
(or a `--pairs_csv` manifest). Pixel-aligned pairs diff directly; mismatched
sizes trigger ORB + RANSAC registration. `--accept_ocr_diff` keeps only diff
candidates whose OCR text actually changed against the authentic page, which
drops rendering artifacts. Review overlays land in `Data/train/real_review/`
before you accept anything. Output: `train_real.csv`, `val_real.csv`.

**Fallback: synthesize tampering** when you have genuine documents but no
pairs:

```bash
python make_synth_dataset.py --root Data/train --val_frac 0.15
```

Applies copy-move, removal (inpaint), and retype edits to authentic pages via
`dataset.synth_tamper()`. The mask is known exactly by construction. Output:
`train_synth.csv`, `val_synth.csv`. The shipped models do not use synthetic
data: OCR-confirmed real labels alone beat the synth+real mix (val pixel F1
0.751 to 0.918), but it remains the bootstrap path for new document types.

Both paths group-split by source document, so a page and everything derived
from it stay on one side of train/val.

**Adding a new dataset: gate it first.**

```bash
python check_forensic_validity.py --images path/to/new/images --sample 30
```

FORENSIC-OK means the JPEG history is intact and the data can feed Stage B
(convert labels with `convert_annotations.py`, mix with `--csv_weights`).
VISUAL-ONLY means it was batch-resized or re-encoded (Roboflow exports do
both) and the ELA/SRM signal is gone; Stage B would train and learn nothing.
Route that data to the YOLO detector instead
(`make_forgery_detector_splits.py`, then ultralytics) and fuse it at inference
with `--detector`.

## Train Stage B

```bash
python train.py --csv Data/train/train_real.csv --val_csv Data/train/val_real.csv \
  --image_root Data/train --epochs 60 --size 512 --backbone resnet34 --no_amp
```

Points that matter:

- `--size` is a training tile, not a page resize. `dataset.py` crops a
  native-resolution window per sample, centered near the tampered region when
  one exists. Downscaling whole pages destroys character strokes and the
  forensic signal with them.
- Only geometric augmentation (flip/rotate/scale/crop) is applied. Re-JPEG,
  blur, mixup, mosaic, and heavy color jitter are deliberately excluded: they
  destroy or fabricate the compression and noise artifacts Stages A/B detect.
- `--csv` takes comma-separated lists; `--csv_weights "3.0,1.0"` gives each
  CSV a fixed batch share regardless of row count, so a big new dataset cannot
  swamp the curated one. The combined model's per-dataset CSVs live in
  `Data/detector_combined/stageb/`.
- `--cache_dir DIR` memoizes forensic stacks as `.npy`, so Stage A runs once
  per image, not per epoch.
- Checkpoints carry their config (backbone, channels) plus tuned thresholds,
  so `infer.py` and `evaluate.py` need no matching flags. Every epoch also
  writes `<out>_last.pth` for exact `--resume`.
- `--init_classifier resnet.pth` warm-starts the encoder from an existing
  ResNet classifier.
- Hardening flags for new models: `--reencode_jitter "75,95"` randomizes the
  pre-stack re-encode quality per training sample so the model cannot
  overfit one compression history (disables the training-set cache), and
  `--srm_norm fixed` uses image-independent SRM scaling. `srm_norm` is
  stored in the checkpoint and applied automatically at inference. The
  shipped models predate both flags.

## Run inference on one image

```bash
python infer.py --image doc.jpg --weights checkpoints/tamper_seg_real_rerun.pth --out_dir results/
# with the visual detector fused in:
python infer.py --image doc.jpg --weights checkpoints/tamper_seg_combined.pth \
  --detector runs/detect/runs_forgery_detector/yolov8n_combined/weights/best.pt --out_dir results/
```

Stage B runs at native resolution (the net is fully convolutional). Writes
three files to `--out_dir`:

- `<name>_mask.png`: the Stage B probability map, 0 to 255. White regions are
  likely edits.
- `<name>_overlay.png`: the page with token boxes. Red/orange boxes with a
  score above them are flagged tokens. Green boxes are tokens that were
  checked and look clean (`--flagged_only` hides them). Thick blue boxes are
  detector-only region findings (a pasted stamp, signature, or photo with no
  OCR text to carry it).
- `<name>_report.json`: one entry per token with its box, recognized text, and
  scores.

How a token gets flagged: `mask_score + style_score + det_score >=
combined_thresh`. `mask_score` comes from the forensic mask inside the box
(1.0 means at threshold), `style_score` from a font-size/stroke-width outlier
check, `det_score` from the optional YOLO detector. No single signal has to
clear its own bar, so two weak signals can combine into a catch. In the
report, `tampered: true` plus `combined_score` tells you the verdict and its
strength; the component scores tell you which signal drove it.

Character granularity: EasyOCR gives word-level boxes and merged boxes are
split at the widest ink gap, so a retyped value glued to its label is scored
separately. For true per-character boxes, run CRAFT and pass its boxes via
`--boxes_json`.

## Evaluate and tune

```bash
python evaluate.py --csv Data/train/val_real.csv --image_root Data/train \
  --weights checkpoints/tamper_seg_real_rerun.pth
```

Reports pixel- and token-level precision/recall/F1, overall and per doctype,
using the exact token front-end `infer.py` uses. Add `--sweep` to grid-search
the attribution thresholds over cached predictions (cheap: the model and OCR
run once) and `--save_profile` to embed the winner into the checkpoint.
`infer.py` then defaults to the tuned thresholds automatically. Re-sweep
whenever meaningful data is added. Use the same `--detector` flags here as at
inference so tuned thresholds transfer.

The shipped real-document profile: `token_thresh 0.2`, `min_frac_hot 0.30`,
`combined_thresh 1.0`, style check off. Why style check off: it fires on
legitimately large text (certificate names, letterheads) and the forensic
mask alone already reaches recall 1.0 on this data. Keep it on for document
sets where retyped fields leave no forensic trace.
