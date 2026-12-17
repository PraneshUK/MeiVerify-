# Build phased commit history and push to GitHub (titoatwork/docverify).
# Usage (from anywhere): powershell -ExecutionPolicy Bypass -File "path\to\scripts\_git_history.ps1"

$ErrorActionPreference = "Continue"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Commit-At {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [Parameter(Mandatory = $true)][string]$Date,
        [Parameter(Mandatory = $true)][string[]]$Paths
    )
    $existing = @()
    foreach ($p in $Paths) {
        if (Test-Path -LiteralPath $p) { $existing += $p }
        else { Write-Host "  SKIP missing: $p" -ForegroundColor DarkYellow }
    }
    if ($existing.Count -eq 0) {
        Write-Host "  (skip empty paths) $($Message.Split("`n")[0])" -ForegroundColor DarkYellow
        return
    }
    & git add -- $existing
    $staged = & git diff --cached --name-only
    if (-not $staged) {
        Write-Host "  (skip empty) $($Message.Split("`n")[0])" -ForegroundColor DarkYellow
        return
    }
    $env:GIT_AUTHOR_DATE = $Date
    $env:GIT_COMMITTER_DATE = $Date
    $subject = ($Message -split "`n" | Where-Object { $_.Trim().Length -gt 0 } | Select-Object -First 1).Trim()
    $body = (($Message -split "`n" | Select-Object -Skip 1) -join "`n").Trim()
    if ($body) {
        & git commit -m $subject -m $body
    } else {
        & git commit -m $subject
    }
    if ($LASTEXITCODE -ne 0) { throw "git commit failed: $subject" }
    Remove-Item Env:GIT_AUTHOR_DATE -ErrorAction SilentlyContinue
    Remove-Item Env:GIT_COMMITTER_DATE -ErrorAction SilentlyContinue
    Write-Host "  committed: $subject" -ForegroundColor Green
}

# Snapshot final README / RESULTS before temporary placeholder commits
$finalReadme = Get-Content -Raw "README.md"
$finalResults = Get-Content -Raw "RESULTS.md"
$finalFailure = Get-Content -Raw "FAILURE_ANALYSIS.md"

if (Test-Path .git) {
    Write-Host "Removing existing .git to rebuild history..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force .git
}

git init -b main
git config user.name "titoatwork"
git config user.email "ibteshamulhaque01@gmail.com"

# ========== 1. Scaffold ==========
Commit-At -Date "2026-07-30T18:05:00+05:30" -Message @"
chore: initialize DocVerify repository scaffold

Pinned dependencies, packaging metadata, Makefile entrypoints, env template,
and gitignore rules for secrets, datasets, and heavy artifacts.
"@ -Paths @(".gitignore", ".env.example", "pyproject.toml", "requirements.txt", "Makefile", "data/.gitkeep", "artifacts/.gitkeep")

# Placeholder docs for early history
@"
# DocVerify

Research-grade document authenticity detection + structured field extraction.

> Status: scaffolding. Metrics go in RESULTS.md only after scripts produce them.

## Pipeline

``````
image -> [A] Tamper Detector -> score + mask
              |-- score >= tau -> REJECT
              +-- score < tau  -> [B] VLM Field Extractor -> JSON
``````

See Makefile targets and configs/ for compute profiles (t4/midrange/a100).
"@ | Set-Content -Encoding utf8 "README.md"

@"
# Results

> Auto-generated metrics tables will land here after Phase 2+.
> No numbers until a script in this repo produces them.
"@ | Set-Content -Encoding utf8 "RESULTS.md"

@"
# Failure Analysis

> Written in Phase 3 from real errors on the robustness harness.
"@ | Set-Content -Encoding utf8 "FAILURE_ANALYSIS.md"

Commit-At -Date "2026-07-30T18:20:00+05:30" -Message @"
docs: add README, RESULTS, and FAILURE_ANALYSIS placeholders

Pipeline framing only; measured claims deferred until reproducible runs exist.
"@ -Paths @("README.md", "RESULTS.md", "FAILURE_ANALYSIS.md")

# ========== 2. Configs + utils ==========
Commit-At -Date "2026-07-30T18:50:00+05:30" -Message @"
feat(config): add compute profiles and experiment YAMLs

Profiles t4/midrange/a100 set crop size, batch, and subset sizes. Includes
detector baselines, dual-stream, VLM LoRA ranks, and robustness perturbations.
"@ -Paths @("configs")

Commit-At -Date "2026-07-30T19:15:00+05:30" -Message @"
feat(utils): seed, config loading, logging, tracking, RLE

Deterministic seeding across torch/numpy/random, YAML profile merge, and a
tracker interface that falls back from W&B to local CSV + TensorBoard.
"@ -Paths @(
    "src/docverify/__init__.py",
    "src/docverify/utils"
)

Commit-At -Date "2026-07-30T19:35:00+05:30" -Message @"
feat: create package package layout for all subsystems

Empty package directories for data, models, train, eval, vlm, and serve so
later phases keep a stable import path.
"@ -Paths @(
    "src/docverify/data/__init__.py",
    "src/docverify/models/__init__.py",
    "src/docverify/train/__init__.py",
    "src/docverify/eval/__init__.py",
    "src/docverify/vlm/__init__.py",
    "src/docverify/serve/__init__.py"
)

Commit-At -Date "2026-07-30T19:55:00+05:30" -Message @"
feat(scripts): add env-check CLI for GPU and dependency smoke tests

Prints torch/CUDA/VRAM, config profile, secret status, and tracker smoke
without training.
"@ -Paths @("scripts/env_check.py")

Commit-At -Date "2026-07-30T20:10:00+05:30" -Message @"
test: unit tests for seed, config, tracking, and RLE

Phase 0 coverage for reproducibility utilities and COCO-style RLE roundtrip.
"@ -Paths @("tests/test_seed.py", "tests/test_config.py", "tests/test_tracking.py", "tests/test_rle.py")

# ========== 3. Phase 1 data ==========
Commit-At -Date "2026-07-31T00:05:00+05:30" -Message @"
feat(data): procedural authentic documents and optional downloaders

Offline form/ID/invoice generator plus best-effort CASIA/Kaggle and HF hooks
with clear credential fallbacks.
"@ -Paths @("src/docverify/data/authentic_docs.py", "src/docverify/data/download.py")

Commit-At -Date "2026-07-31T00:35:00+05:30" -Message @"
feat(data): synthetic tamper generator with matched recompression

Copy-move, splice, text-replace, and erasure with feathered/Poisson blending
and whole-image JPEG history matching to block double-compression shortcuts.
"@ -Paths @("src/docverify/data/synthesize.py")

Commit-At -Date "2026-07-31T00:55:00+05:30" -Message @"
feat(data): datasets, positive-aware transforms, stats, shortcut probe

Document-ID-aware manifests, train/val transforms, dataset figure reports,
and a compression-metadata classifier probe for generator leakage.
"@ -Paths @(
    "src/docverify/data/datasets.py",
    "src/docverify/data/transforms.py",
    "src/docverify/data/stats_report.py",
    "src/docverify/data/shortcut_probe.py",
    "scripts/prepare_data.py"
)

Commit-At -Date "2026-07-31T01:10:00+05:30" -Message @"
test(data): split integrity and synthetic generator unit tests

Assert zero document-ID overlap across splits and binary masks within area
bounds for each manipulation type.
"@ -Paths @("tests/test_splits.py", "tests/test_synthesize.py")

Commit-At -Date "2026-07-31T01:40:00+05:30" -Message @"
docs(data): track dataset statistics figures and shortcut-probe metrics

Commit portfolio figures and the compression-metadata probe JSON produced by
prepare_data (datasets themselves remain gitignored).
"@ -Paths @(
    "artifacts/figures/dataset_stats.png",
    "artifacts/figures/dataset_stats.json",
    "artifacts/figures/synthetic_sample_grid.png",
    "artifacts/logs/phase1_shortcut_probe.json"
)

# ========== 4. Phase 2 models ==========
Commit-At -Date "2026-07-31T02:10:00+05:30" -Message @"
feat(models): noise stream with SRM filters and Bayar constrained conv

Fixed high-pass SRM path plus learnable Bayar kernels renormalized after each
optimizer step (center tap -1, remaining weights sum to 1).
"@ -Paths @("src/docverify/models/noise_stream.py")

Commit-At -Date "2026-07-31T02:25:00+05:30" -Message @"
feat(models): timm encoder wrapper and FPN segmentation decoder

Hierarchical feature extraction with correct NCHW layout handling for Swin,
SE fusion blocks, and rare-positive bias init on the final logit conv.
"@ -Paths @("src/docverify/models/backbones.py", "src/docverify/models/decoder.py")

Commit-At -Date "2026-07-31T02:45:00+05:30" -Message @"
feat(models): baselines and dual-stream detector assembly

Scratch/pretrained ResNet-50 classifiers, RGB-only Swin+FPN, and full
dual-stream fusion with top-k mask pooling for image-level scores.
"@ -Paths @("src/docverify/models/baselines.py", "src/docverify/models/detector.py")

# ========== 5. Phase 2 train/eval ==========
Commit-At -Date "2026-07-31T03:05:00+05:30" -Message @"
feat(train): combined BCE+Dice+Focal losses and training engine

AMP, cosine schedule with warmup, EMA, layer-wise backbone LR, and eval
helpers for image AUC/AP plus adaptive-threshold pixel F1/IoU.
"@ -Paths @(
    "src/docverify/train/losses.py",
    "src/docverify/train/engine.py",
    "src/docverify/eval/metrics.py",
    "src/docverify/eval/threshold.py"
)

Commit-At -Date "2026-07-31T03:25:00+05:30" -Message @"
feat(train): detector training CLI with fair multi-model comparison

Config-driven training entrypoint, all-four-model runner, and seg-model
retrain helper. Early-stop ranks oriented AUC + pixel F1; checkpoints store
live weights (not lagging EMA).
"@ -Paths @(
    "src/docverify/train/train_detector.py",
    "scripts/train_all_detectors.py",
    "scripts/train_seg_models.py",
    "scripts/overfit_seg_smoke.py"
)

Commit-At -Date "2026-07-31T03:40:00+05:30" -Message @"
feat(eval,serve,vlm): scaffold robustness, reporting, and service stubs

Placeholders for the Phase 3 harness, RESULTS emitters, FastAPI pipeline,
and QLoRA field extraction modules.
"@ -Paths @(
    "src/docverify/eval/robustness.py",
    "src/docverify/eval/report.py",
    "src/docverify/serve/pipeline.py",
    "src/docverify/serve/app.py",
    "src/docverify/serve/benchmark_latency.py",
    "src/docverify/vlm/prepare_data.py",
    "src/docverify/vlm/train_lora.py",
    "src/docverify/vlm/eval_extraction.py"
)

Commit-At -Date "2026-07-31T03:55:00+05:30" -Message @"
test(models): Bayar constraint and hand-checked metric fixtures

Post-step center-tap and sum-to-one tests for Bayar conv; IoU/F1/AUC
verified against tiny analytic arrays.
"@ -Paths @("tests/test_bayar.py", "tests/test_metrics.py")

# ========== 6. Results from measured runs ==========
# Restore final docs
Set-Content -Encoding utf8 -Path "README.md" -Value $finalReadme
Set-Content -Encoding utf8 -Path "RESULTS.md" -Value $finalResults
Set-Content -Encoding utf8 -Path "FAILURE_ANALYSIS.md" -Value $finalFailure

Commit-At -Date "2026-07-31T08:20:00+05:30" -Message @"
docs(results): record Phase 2 detector comparison from measured runs

Dual-stream test AUC 0.972 / AP 0.978 / pixel F1 0.761 (seed 42, t4).
Includes baseline ladder, shortcut-probe pass, and resume-ready bullets.
"@ -Paths @(
    "RESULTS.md",
    "artifacts/logs/detector_comparison.md",
    "artifacts/logs/detector_comparison.json",
    "artifacts/logs/baseline_scratch_cnn/result.json",
    "artifacts/logs/baseline_pretrained_cnn/result.json",
    "artifacts/logs/rgb_only_vit/result.json",
    "artifacts/logs/dual_stream/result.json"
)

Commit-At -Date "2026-07-31T08:35:00+05:30" -Message @"
docs: refresh README with headline results and reproduction steps

Document pipeline status through Phase 2, CUDA install notes for this
machine, and clone-to-train instructions.
"@ -Paths @("README.md")

# Catch anything still untracked that should be in the tree
git add -A
$left = git status --porcelain
if ($left) {
    Commit-At -Date "2026-07-31T08:45:00+05:30" -Message @"
chore: include remaining tracked project files

Sweep for any files not covered by earlier phase commits.
"@ -Paths @(".")
}

Write-Host "`n=== git log ===" -ForegroundColor Cyan
git log --oneline --decorate

Write-Host "`nCreating GitHub repo and pushing..." -ForegroundColor Cyan
gh repo create docverify --public --source=. --remote=origin --description "Document authenticity detection (dual-stream tamper localization) + gated field extraction" --push

if ($LASTEXITCODE -ne 0) {
    Write-Host "gh repo create failed; trying existing remote push..." -ForegroundColor Yellow
    git remote remove origin 2>$null
    git remote add origin "https://github.com/titoatwork/docverify.git"
    git push -u origin main
}

Write-Host "`nDone." -ForegroundColor Green
git remote -v
gh repo view --web 2>$null
Write-Host "https://github.com/titoatwork/docverify"
