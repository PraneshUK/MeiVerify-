# Technical Plan: Character-Level Document Tampering Localization

## Status (July 2026)

All three stages are built, trained, and evaluated. Two Stage B checkpoints
ship: a real-document model (val pixel F1 0.915, token F1 1.000, small val
set) and a combined model that adds the d1 certificate dataset. A YOLOv8n
visual detector covers re-encoded data whose forensic signal is gone. The
purpose-built baselines in section 7 are not benchmarked yet. Generalization
beyond the training templates is the main open problem, now quantified: a
leave-one-template-out fold scores pixel F1 0.000 on the held-out family
(5.7) while stress tests show recompression costs nothing and resampling is
fatal (5.6).

## 1. Problem statement

Detect whether a JPEG of an identity document or credential (degree,
marksheet, payslip, offer letter, certificate) has been altered, and localize
the alteration precisely enough to name the individual letters and numbers
that changed. A region blob is not enough; the output must read "the salary
field 173229 was edited".

The requirement has two parts: per-pixel evidence (which pixels were touched)
and attribution (which characters those pixels spell). Both must run on
single, unpaired JPEGs at inference time.

## 2. Why Grad-CAM was replaced

The previous system was a ResNet binary classifier (real/fake) visualized
with Grad-CAM. It cannot meet the requirement, for three structural reasons:

**Resolution ceiling.** Grad-CAM is computed at the last conv layer. A
224x224 input gives a 7x7 (at best 14x14) map, so each cell upsamples to
16 to 32 pixels, wider than a character stroke. The heatmap is intrinsically
blurry. Changing layers or smoothing only moves the blur.

**It explains a classification, not a location.** Grad-CAM highlights
whatever drove the "fake" decision. A model can decide "fake" from a global
cue and light up an unrelated region. Highlighted is not the same as
tampered.

**No pixel-level supervision.** The classifier only ever saw image-level
labels. The information "which pixel was edited" was never trained into the
network, so no visualization can recover it.

The fix is to make localization its own supervised task, trained against
polygon ground truth, and to add an explicit attribution step from mask to
characters. The old classifier is not discarded: `train.py --init_classifier`
can reuse its weights as the segmentation encoder.

## 3. Pipeline design

```
JPEG -> [A] forensic stack (RGB+ELA+SRM) -> [B] U-Net mask -> [C] OCR overlay -> tokens
```

### Stage A: forensic feature extraction (`forensics.py`)

Tampering leaves traces that are invisible to the eye but present in image
statistics, and JPEG makes two of them cheap to expose:

- **ELA** (error level analysis): re-encode at a known quality and take the
  difference. A region edited after the original compression compresses
  differently and stands out.
- **SRM noise residuals**: three classic steganalysis high-pass kernels.
  Pasted, retyped, or generated content carries a different noise signature
  than its surroundings.

These are stacked with RGB into a 7-channel input. RGB stays in the stack so
the model can also learn visual tells; on re-encoded data it is the only
stream still carrying signal. Every image is first re-encoded to one shared
JPEG quality (`reencode_jpeg`, q=92) because the authentic and tampered
source files in this project were saved at different qualities, a page-wide
shortcut ELA would otherwise latch onto instead of the local edit.

A copy-move self-similarity map was built (`copy_move_similarity`) but is not
wired in: on these templated documents, borders and repeated field labels are
genuinely pixel-identical repeats, and no pixel-level filter separated them
from real copy-move edits (details in its docstring).

### Stage B: segmentation (`model.py`, `train.py`)

A U-Net with a ResNet-34 encoder takes the 7-channel stack and outputs a
full-resolution per-pixel tampering logit map. Segmentation replaces Grad-CAM
because it is trained directly against polygon masks: location is the
supervised target, not a post-hoc explanation. A U-Net decoder with skip
connections preserves stroke-width detail that a classifier throws away.

The encoder is a stock torchvision ResNet with the first conv adapted to 7
channels (RGB weights kept, forensic channels initialized from their scaled
mean), so ImageNet pretraining and the old classifier's weights both
transfer.

### Stage C: attribution (`attribution.py`)

A text detector (EasyOCR by default; CRAFT or PaddleOCR pluggable) produces
word boxes. For each box, the mask inside it is aggregated (mean, max,
fraction of hot pixels), and the box is flagged when the combined score
clears one threshold:

```
mask_score + style_score + det_score >= combined_thresh
```

Three additive signals, each normalized so 1.0 means "at its own threshold":

- `mask_score`: the forensic mask evidence inside the box.
- `style_score`: a typography check (font size and stroke width vs the page's
  body text). Catches clean retypes that leave no compression trace.
- `det_score`: an optional YOLO fake-field detector, for data whose forensic
  history is destroyed (see 4.3).

Additive fusion lets two weak signals combine into a catch that neither would
trigger alone. Merged OCR boxes are split at the widest ink gap so a retyped
value glued to its label is scored separately. Detector hits with no OCR text
under them (stamps, signatures, photos) are reported as region-level
findings instead of being dropped.

## 4. Training setup

### 4.1 Data and labels

Training labels come from diffing 150 real tampered/authentic page pairs
(`make_real_dataset.py`). Pairs are registered with ORB + RANSAC when not
pixel-aligned, diffed, and each diff candidate is kept only if the OCR text
inside it actually changed against the authentic page (`--accept_ocr_diff`).
Raw diff magnitude mislabeled template artifacts as edits: it ranked a
constant "Human Resources" line above a real salary edit. The OCR gate fixed
that, lifting val pixel F1 from 0.751 (raw-diff `--accept_top1` labels) to
0.918 (OCR-confirmed labels, `logs/eval_tuned.log`), both trained on real
pairs only.

Result: 256 train rows and 44 val rows over four doctypes, group-split by
source document so a page and its derived images never straddle train/val.

The combined model adds the d1 certificate dataset (Roboflow export) as a
second CSV, converted to polygon labels (`Data/detector_combined/stageb/`).
It was trained with `--csv "first_train_stageb.csv,d1_train_stageb.csv"
--csv_weights "1.0,1.0"`, 60 epochs, size 512, resnet34, `--no_amp`: each
dataset gets an equal batch share regardless of row count, so the larger
added set cannot swamp the curated one.

### 4.2 Synthetic tamper generation

`make_synth_dataset.py` synthesizes tampered pages from authentic ones with
three modes (copy-move, removal/inpaint, retype), mask known exactly by
construction. It was the original bootstrap path and remains the fallback for
document types with no real pairs. It is not in the shipped models' training
data: once real tampered/authentic pairs could be diffed into labels,
training moved to real pairs entirely and synthetic data was dropped.

### 4.3 The forensic-validity gate

Batch-resized exports (Roboflow resizes and re-encodes) destroy the ELA/SRM
history; the stress tests in 5.6 show resampling is the fatal step, while a
single uniform re-encode alone is survivable. Stage B trains fine on dead
data and learns nothing: the real-only model scores exactly 0.000 pixel F1
on d1 certificates.
`check_forensic_validity.py` gates every new dataset. FORENSIC-OK data feeds
Stage B; VISUAL-ONLY data goes to a YOLOv8 fake/true field detector trained
on leakage-free grouped splits (`make_forgery_detector_splits.py`; Roboflow's
own split scatters augmented copies of one page across train/valid/test) and
is fused back in at inference as `det_score`.

### 4.4 Loss and imbalance

Loss is BCE + Dice. Tampered pixels are a tiny fraction of a page; plain BCE
collapses to predicting "clean" everywhere, and Dice directly optimizes
overlap under that imbalance. AdamW (lr 1e-4, wd 1e-4), cosine schedule, 60
epochs, batch 8.

Training samples are 512px tiles cropped at native resolution, centered near
the tampered region (with jitter) when one exists. Resizing whole pages to a
square crushes character strokes past the point ELA/SRM differences survive.
Inference needs no tiling: the net is fully convolutional and runs whole
pages natively.

### 4.5 Augmentation policy

Only geometric augmentation is used: flips, rotation, scale, crop.
**Re-JPEG, mixup, and mosaic are explicitly excluded, along with blur and
heavy color jitter, because they destroy the forensic channels.** ELA is a
statement about the image's compression history; re-encoding it rewrites that
history everywhere and erases the local anomaly. Mixup and mosaic blend or
stitch pixels from different sources, which fabricates splice-like noise
seams on genuine content and teaches the model that its own inputs lie.
These augmentations are standard in RGB-only detection pipelines (the
Tianchi YOLO baseline lists them), and inappropriate here for exactly that
reason: this model's input is not a picture, it is forensic evidence.

## 5. Results

All numbers below are from logs and evaluations in this repo (`logs/`,
reproduced with `evaluate.py`). Val sets are small; read accordingly.

### 5.1 Stage B training

60 epochs on the real-pair labels. Tile-level val pixel F1 reaches 0.944
(epoch 56). The first training run (`tamper_seg_real.pth`, best 0.946) and
this from-scratch rerun from regenerated labels land 0.001 apart, so the
labeling + training pipeline is reproducible end to end.

![Training curves](figures/training_curves.png)

### 5.2 Real-document model, full pipeline (val_real: 44 images, 22 with GT)

With the swept profile (`token_thresh 0.2, min_frac_hot 0.30,
combined_thresh 1.0`, style check off), from `logs/rerun_eval_real.log`:

| doctype | imgs | w/gt | pix P | pix R | pix F1 | tok P | tok R | tok F1 |
|---|---|---|---|---|---|---|---|---|
| degree | 14 | 7 | 0.914 | 0.916 | 0.915 | 1.000 | 1.000 | 1.000 |
| marksheet | 4 | 2 | 0.845 | 0.986 | 0.910 | 1.000 | 1.000 | 1.000 |
| offer_letter | 10 | 5 | 0.881 | 0.983 | 0.929 | 1.000 | 1.000 | 1.000 |
| payslip | 16 | 8 | 0.866 | 0.940 | 0.902 | 1.000 | 1.000 | 1.000 |
| **ALL** | **44** | **22** | **0.905** | **0.926** | **0.915** | **1.000** | **1.000** | **1.000** |

The sweep matters: at the untuned default thresholds the original
real-document checkpoint scored token precision 0.672 (`logs/eval_ocr.log`). The two profile choices
that fixed it: style check off (it fired on legitimately large certificate
text) and `min_frac_hot` 0.10 to 0.30 (tokens next to an edit caught slivers
of mask bleed; real edits fill their box).

Per-image pixel IoU on the 22 tampered val images: median 0.844, range 0.782
to 0.913. Of the 22 clean val images, 1 had any false-positive pixels at all
(49 px).

![Per-image IoU](figures/per_image_iou.png)

### 5.3 Combined model (adds d1 certificates)

Evaluated on the combined val split (70 images, 48 with GT),
`logs/eval_combined_stageb.log`:

| doctype | imgs | w/gt | pix F1 | tok P | tok R | tok F1 |
|---|---|---|---|---|---|---|
| degree | 14 | 7 | 0.906 | 1.000 | 1.000 | 1.000 |
| marksheet | 4 | 2 | 0.914 | 1.000 | 1.000 | 1.000 |
| offer_letter | 10 | 5 | 0.935 | 1.000 | 1.000 | 1.000 |
| payslip | 16 | 8 | 0.900 | 1.000 | 1.000 | 1.000 |
| d1_cert | 26 | 26 | 0.681 | 1.000 | 0.333 | 0.500 |
| **ALL** | **70** | **48** | **0.790** | **1.000** | **0.574** | **0.729** |

Two readings. First, no regression: the four original doctypes stay at 0.90+
pixel F1 and perfect token scores. Second, partial transfer to hostile data:
d1 is re-encoded (ELA/SRM dead), and the real-only model scores 0.000 on it
(`logs/eval_real_on_d1.log`); the combined model reaches pixel F1 0.681 and
finds a third of the tampered regions at perfect token precision, entirely
from the RGB stream. Token recall is also structurally capped on d1: most of
its labeled fake regions are stamps, signatures, and photos with no OCR-able
text (38 of 52 on the d1 test split), which a token-level metric cannot
credit. Those show up as detector region findings instead. On this data the
visual detector is the primary signal and Stage B is a bonus.

![Per-doctype F1](figures/per_doctype_f1.png)

On the held-out d1 **test** split (19 images, all with GT,
`logs/eval_combined_d1test.log`) the combined model does markedly better on
pixels: precision 0.901, recall 0.927, F1 0.914, with token precision 1.000
and token recall 0.250. The token recall is structurally capped there: 38 of
the 52 labeled fake regions on that split contain no OCR-able text.

A caveat on the d1 numbers: the grouped d1 split is 209/26/19 images from
12/2/2 unique source documents, so the 26 val images are augmented copies of
2 pages (f6, f7) and the 19 test images of 2 more. The effective sample per
split is 2, not 19 or 26. Per-image pixel IoU on val
clusters accordingly: median 0.40 on the f6 copies, 0.60 on the f7 copies.
Both val pages share a visible false positive, the university emblem, part
of the pixel-precision loss on d1 val (0.531). The val/test gap (0.681 vs
0.914) is what template-heavy small splits look like; treat per-page
variance, not the averages, as the signal.

![Per-image IoU on d1](figures/per_image_iou_d1.png)

Qualitative examples with the fused detector show the two regimes of the
combined score. On f6 the flagged signature tokens carry `mask_score` 0.0 and
ride entirely on the detector; on f7 the mask fires on the stamp and
signature and the detector adds on top. In both, the tampered stamp itself
has no OCR text, so it surfaces as a blue detector region finding, not a
token:

![Combined model on d1](figures/qualitative_d1.png)

### 5.4 Visual detector (YOLOv8n fake/true fields)

From `logs/eval_yolo_combined.log` and `logs/rerun_yolo_test.log`:

| model | eval set | mAP50 | mAP50-95 | notes |
|---|---|---|---|---|
| yolov8n_combined | d1 test (19 imgs, 57 inst) | 0.700 | 0.518 | `fake` class 0.985 |
| yolov8n_combined | first-dataset val (44 imgs, 22 inst) | 0.995 | 0.914 | P 0.996, R 1.000 |
| yolov8n_grouped_rerun | d1 test | 0.696 | 0.470 | d1-only baseline |

The `true` class sits at mAP50 0.415 on d1 test with only 5 instances; that
number is noise. Retraining on both datasets held d1 performance while adding
near-perfect detection on the first dataset.

### 5.5 Qualitative examples

Real-only model, inference outputs from `results_v3/` (produced by
`infer.py`):

![Qualitative examples](figures/qualitative_examples.png)

The masks are sharp enough that Stage C flags exactly the edited tokens: the
retyped name on the degree, the edited net-payable amount on the payslip, the
edited role and salary on the offer letter, with every other token on the
page checked and passed.

### 5.6 Robustness stress tests

What actually kills the forensic signal was measured directly
(`logs/quality_stress.log`, real-only model, pixel metrics on val_real):

- **Uniform recompression: harmless.** Re-encoding every val image at
  quality 95 down to 60 before inference leaves pixel F1 at 0.915 at every
  step. A single page-wide re-encode shifts the whole page's statistics
  together, so the local difference the model keys on survives.
- **Resampling: fatal in proportion to resolution loss.** An
  aspect-preserving downscale to max side 640 plus q75 collapses F1 to 0.030
  (INTER_AREA) or 0.004 (INTER_LINEAR); interpolation choice does not matter.
  A 640x640 stretch, which shrinks one axis much less, keeps F1 at 0.826 on
  these in-distribution templates.

![Stress tests](figures/stress_tests.png)

This sharpens the d1 story: Roboflow's re-encode was likely survivable; the
batch resize is what destroyed the signal. It also confirms two design
choices with numbers: training on native-resolution tiles instead of resized
pages, and gating ingest on resize evidence. Caveat: this is one page-wide
transform on known templates. Localized recompression (a pasted region with
its own JPEG history erased by a later save) and unknown templates are not
covered by this test.

### 5.7 Leave-one-template-out: generalization fails hard

One fold of the leave-one-doctype-out protocol was run: train on marksheet,
offer_letter, and payslip (196 rows), test on all 74 degree pages the model
has never seen (37 with GT). Same architecture, settings, and thresholds as
the shipped model. Logs: `logs/loto_degree_train.log`,
`logs/loto_degree_eval.log`, `logs/loto_degree_eval_indist.log`; weights:
`checkpoints/tamper_seg_loto_degree.pth`.

| model | in-dist val pix F1 | held-out degree pix F1 |
|---|---|---|
| LOTO, full 7-channel (RGB+ELA+SRM) | 0.919 | 0.000 |
| LOTO, forensic-only (`--no_rgb`, ELA+SRM) | 0.918 | 0.027 |
| reference: shipped model on degree (in-distribution) | | 0.915 |

Token metrics follow pixel metrics: 1.000 in-distribution, 0.000 held-out,
for both variants.

The failure mode is not silence. Probing the raw output on degree pages
shows the full model fires weakly on the entire page (every pixel above 0.1)
with confident peaks (max 0.96, roughly 12k pixels above 0.5 per page) that
overlap the actual edits nowhere. On an unseen template the page itself
reads as anomalous, and localization degenerates into exactly the
"highlighted is not tampered" behavior this pipeline was built to escape.

The forensic-only row kills the tempting explanation. If template
memorization lived in the RGB stream, dropping RGB would restore
generalization; it does not (0.027, useless). Even the ELA/SRM responses are
read template-dependently: the residuals depend on each template's fonts,
ink, and textures, and with only three layouts to supervise on, the model
binds "tampered" to layout-specific residual patterns. Two conclusions
follow. First, RGB contributes nothing measurable to in-distribution
localization on forensically-alive data (0.918 vs 0.919); its value is
confined to forensically-dead inputs (the d1 case). Second,
within-distribution accuracy says nothing about the next template family,
and no cheap architectural cut fixes that: data diversity is the binding
constraint. Logs: `logs/loto_norgb_train.log`, `logs/loto_norgb_eval.log`,
`logs/loto_norgb_eval_indist.log`.

## 6. Limitations

**Small, homogeneous evaluation sets.** 22 to 48 GT images per split, and
the documents are template-rendered pages from a handful of layouts. The
1.000 token scores mean "nothing left to catch on this sample", not
"solved". The d1 val/test gap (pixel F1 0.681 vs 0.914, each split
effectively 2 source pages) shows how template-sensitive the numbers are.

**One capture pipeline.** Every training image shares a similar creation
history: rendered, saved as JPEG once or twice, never printed, scanned, or
photographed. The forensic channels are tuned to that world; `reencode_jpeg`
at q=92 exists specifically to patch a quality confound in this corpus.

**One tamper distribution.** All labeled edits come from one pair-generation
process. No splices from foreign documents, no AIGC inpainting, and no
labeled copy-move in the training data. The labels also do not record edit
type, so there is no per-tamper-type breakdown.

**Token-level, not character-level, evaluation.** Attribution is evaluated
at OCR word/sub-word granularity. CRAFT per-character boxes plug in via
`--boxes_json` but have not been benchmarked, and no per-character
precision/recall exists yet.

**d1 token recall is low (0.250 test, 0.333 val).** Mostly structural (most
d1 tamper regions have no OCR text) and the detector covers those as region
findings, but pixel precision also swings 0.531 to 0.901 between the two
tiny splits.

**Copy-move remains uncovered by Stage A.** The self-similarity map false
positives on templated repeats; the style check is the current mitigation.

**Thresholds are per-corpus.** The embedded profile was swept on this val
set. A new document source needs its own sweep; there is no automatic
calibration.

## 7. Future plans: improving generalization

The model generalizes within its training distribution and demonstrably not
outside it (0.000 on d1 before retraining). Closing that gap is a data and
evaluation problem more than an architecture problem, in this order:

**7.1 Diversify the data.** Now measured as the binding constraint: one
leave-one-template-out fold drops pixel F1 from 0.919 to 0.000 (5.7). More
templates, more layouts, and more capture pipelines: print-rescan, phone
photos, multi-generation JPEG, PDF-to-image exports. Every new source goes through
`check_forensic_validity.py` first; forensically dead sources feed the
detector path instead. Include a large pool of genuine documents from
sources the model has never seen, because the production-relevant metric is
the false-positive rate on clean pages, and 22 clean images cannot measure
it.

**7.2 Bring back synthesis, done forensically right.** The synth generator
was dropped because its labels lost to real-pair labels, not because
synthesis is wrong. A v2 generator should apply edits before the final JPEG
encode with randomized quality, add splices from other documents and
AIGC/inpainting fills, and record the edit type per sample. That yields
unlimited forensic-consistent training data plus the per-tamper-type
breakdown that is currently missing. Mix with real labels via
`--csv_weights` so real pairs stay dominant.

**7.3 Harden the forensic front-end.** Partly implemented: `train.py` now
has `--reencode_jitter LO,HI` (randomize the pre-stack re-encode quality per
training sample instead of fixing q=92) and `--srm_norm fixed`
(image-independent SRM scaling; stored in the checkpoint and applied
automatically at inference). No shipped model uses them yet; they matter for
the next retrain. The quality and resize stress curves are measured (5.6):
recompression is a non-issue, so the open hardening problem is resampled
inputs, which likely needs training data that includes resampled pages with
labels, or explicit routing of resampled inputs to the visual-detector path.

**7.4 Evaluate for generalization, not just accuracy.** Started: the first
leave-one-template-out fold is measured (5.7) and should become the headline
metric as the other three folds are run. Add character-level
scoring via CRAFT boxes, and an external benchmark the field already uses
(DocTamper's test sets, or FSD's per-character payslip ground truth) so
numbers are comparable beyond this repo.

**7.5 Benchmark purpose-built architectures.** Worth running against the
ResNet U-Net on the same splits:

- **CAT-Net**: JPEG/DCT-aware, learns double-quantization artifacts; the
  closest match to this project's JPEG-centric framing.
- **TruFor**: Noiseprint++ residual plus a transformer fusion; strong general
  manipulation localizer with a confidence map. Its pretrained weights could
  also serve as a fourth additive signal in Stage C without any retraining.
- **PSCC-Net**: progressive spatio-channel correlation, coarse-to-fine masks.
- **MVSS-Net**: multi-view (noise + boundary) supervision, designed to limit
  false positives on authentic images.
- Document-specific: DocTamper/DTD (Swin-based) and CTP-Net, which target
  character-level document forgery directly.

**7.6 Calibrate per source.** Keep the embedded-profile mechanism but make
calibration a first-class step: each document source (scanner fleet, upload
channel) gets its own threshold sweep on a small labeled sample, and clean
corpora set the operating point for an acceptable false-positive rate.

## Missing results

Claimed or expected numbers that do not exist in this repo:

- **Character-level precision/recall.** Never measured; evaluation is
  token-level.
- **Per-tamper-type performance** (copy-move vs inpaint vs retype). Not
  recorded in the real-pair labels; no breakdown exists.
- **Combined Stage B training curve.** The exact training command is on
  record (60 epochs, size 512, resnet34, `--no_amp`, `--csv_weights
  "1.0,1.0"`), but the per-epoch loss/F1 output was not saved, so no training
  curve exists for this model.
- **The 0.751 baseline's raw log.** The number is real but was mislabeled in
  earlier repo docs as a "synth+real mix" result: it is the raw-diff
  `--accept_top1` labeler evaluated on val_real (real-only training), the
  direct predecessor of the 0.918 OCR-diff labeler. Its training log survives
  (`logs/train_real.log`, 60 epochs, best tile val F1 0.819, finished just
  before the OCR relabel), but the full-pipeline evaluation log does not, and
  the number cannot be re-verified cheaply: both that run and the OCR-diff
  retrain saved to `tamper_seg_real.pth`, so the baseline checkpoint was
  overwritten. Reproducing 0.751 means regenerating `--accept_top1` labels
  and retraining. No direct synth+real vs real-only evaluation is on record
  anywhere.
- **Baseline benchmarks** for CAT-Net, TruFor, PSCC-Net, MVSS-Net, DocTamper:
  not run.
- **Genuine-document false-positive rate at scale.** Only the 22 clean val
  images cover it (1 image with 49 stray FP pixels, 0 false token flags).
