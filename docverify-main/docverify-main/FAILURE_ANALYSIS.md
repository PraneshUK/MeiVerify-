# Failure Analysis

> Written from real Phase 3 robustness + clean-eval errors on `dual_stream`
> (checkpoint `artifacts/checkpoints/dual_stream/best.pt`, seed 42, profile `t4`).
> Numbers regenerable via `python -m docverify.eval.robustness` and
> `python -m docverify.eval.failure_analysis`.

## Setup

| Item | Value |
|------|-------|
| Model | dual_stream (Swin-T RGB + SRM/Bayar noise stream + FPN) |
| Clean test AUC / AP | **0.972 / 0.978** |
| Clean pixel F1 / IoU | **0.761 / 0.657** (Phase 2 table; harness crop eval similar) |
| Robustness test set | full test split (n=400) |
| Failure mining subset | 200 test samples |

## Worst-performing perturbation

**`print_scan` severity 2** — `rotation_deg=3`, `paper_texture=0.1`, `moire=0.06`, `resample=0.8`

| Metric | Clean | Perturbed | Gap |
|--------|------:|----------:|----:|
| Image AUC | 0.972 | **0.504** | **0.469** |
| Pixel F1 | ~0.75 | **0.155** | large |

Same family dominates RGB-only as well (worst AUC **0.354**, gap **0.615**). Dual-stream is still weak under print–scan but **less collapsed** than RGB-only (+0.15 AUC in the worst cell).

### Mechanism

Print–scan combines:

1. **Geometric warp** (small rotation) — misaligns any residual that depends on axis-aligned JPEG grid structure.
2. **Paper texture + moiré** — injects structured high-frequency noise that is *not* manipulation evidence, flooding the noise stream (SRM / Bayar).
3. **Resample** — aliases away sub-pixel blending seams and block-boundary discontinuities.

Net effect: the cues both streams rely on (sharp seams, compression inconsistency) are scrambled. This is the classic gap between **digital splicing** and **physically re-captured** forgeries — and the operational regime for “photo of a printed fake ID.”

## Other high-damage families (dual_stream)

Sorted by perturbed AUC (lowest first):

| Perturbation | AUC | Pixel F1 | ΔAUC |
|--------------|----:|---------:|-----:|
| print_scan (sev 2) | 0.504 | 0.155 | −0.469 |
| print_scan (sev 1) | 0.547 | 0.289 | −0.425 |
| brightness/contrast +30% | 0.578 | 0.457 | −0.394 |
| brightness/contrast +20% | 0.583 | 0.513 | −0.389 |
| realistic_upload | 0.600 | 0.439 | −0.372 |
| downscale 0.35× | 0.604 | 0.306 | −0.369 |
| gaussian blur σ=1.5 | 0.606 | 0.310 | −0.366 |
| motion blur k=9 | 0.635 | 0.366 | −0.337 |

**Relatively robust:** mild JPEG (q≥60), mild negative brightness, light noise, gaussian blur σ=0.5.

## Clean-set error taxonomy (200-sample mine)

| Kind | Count | Notes |
|------|------:|-------|
| ok | 157 | Correct image-level decision at score thr 0.5 |
| false_negative | 42 | Tampered page scored &lt; 0.5 (often tiny text-replace / erasure) |
| false_positive | 1 | Authentic scored ≥ 0.5 |
| poor_localization | 0* | *With thr=0.5 on this subset after GT-centered crop; low-IoU cases still exist under blur/print-scan |

False negatives cluster on **small-area** manipulations (text replacement / erasure with area ≪ 1%), where top-k pooling can still fire weakly but the classification head under-calls.

## Qualitative examples

| Grid | Path |
|------|------|
| Clean false negatives | `artifacts/figures/failures/false_negatives_clean.png` |
| Clean false positives | `artifacts/figures/failures/false_positives_clean.png` |
| Degradation curves (dual_stream) | `artifacts/figures/robustness/degradation_dual_stream.png` |
| Clean vs worst AUC (all models) | `artifacts/figures/robustness/clean_vs_worst_auc.png` |

## Cross-model robustness reading

| Model | Clean AUC | Worst AUC | Gap |
|-------|----------:|----------:|----:|
| scratch CNN | 0.602 | 0.419 | 0.182 |
| pretrained CNN | 0.362† | 0.306 | 0.056 |
| RGB-only Swin | 0.969 | **0.354** | **0.615** |
| dual_stream | 0.972 | **0.504** | **0.469** |

† Polarity issues on clean; not a useful robustness baseline alone.

**Takeaway:** strong clean metrics hide a large operational gap. Dual-stream’s noise path **does not fix** print–scan, but it **shrinks the worst-case collapse** vs RGB-only. Interview story: report clean **and** worst-case, and own the gap.

## What we would try next (two weeks)

1. **Print–scan / blur-aware train augmentation** — mild rotation, paper noise, motion blur, stronger brightness (currently train augs under-cover these).
2. **Phase 3.5: ELA / DCT channel** — cheap recompression residual as a third stream, re-run this harness.
3. **Tile-and-stitch inference** — so screenshot/downscale paths do not depend on a single GT-centered crop.
4. **Score calibration under shift** — temperature scaling per perturbation family on val only.
5. **Real held-out set** (IMD2020 / Coverage / internal KYC fakes) — synthetic print–scan is a proxy, not a substitute.

## Repro

```bash
python -m docverify.eval.robustness --profile t4 --skip-adv
python -m docverify.eval.plot_robustness
python -m docverify.eval.failure_analysis --experiment dual_stream --profile t4
```
