"""Central path configuration linking all 7 workspace repositories."""

from __future__ import annotations

from pathlib import Path

PLATFORM_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PLATFORM_ROOT.parent

DOCAUTH_ROOT = WORKSPACE_ROOT / "DocAuth-master"
TAMPER_ROOT = WORKSPACE_ROOT / "Document-Tampering-Detection-main" / "Document-Tampering-Detection-main"
DOCVERIFY_ROOT = WORKSPACE_ROOT / "docverify-main" / "docverify-main"
AI_DETECTOR_ROOT = WORKSPACE_ROOT / "ai-image-detector-main" / "ai-image-detector-main"
SYNTHSCOPE_ROOT = WORKSPACE_ROOT / "SynthScope-main" / "SynthScope-main"
COMPTRACE_ROOT = WORKSPACE_ROOT / "CompTrace-DCT"
COMPTRACE_MANIFEST_JSON = COMPTRACE_ROOT / "dataset_manifest.json"
COMPTRACE_MODELS_DIR = PLATFORM_ROOT / "models" / "comptrace"
COMPTRACE_OUTPUT_DIR = COMPTRACE_ROOT / "output"

DATA_DIR = PLATFORM_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
DOCX_SAMPLE_PATH = SAMPLES_DIR / "sample_document.docx"
COMPTRACE_SAMPLE_DEMO = SAMPLES_DIR / "comptrace_spliced_demo.jpg"
COMPTRACE_SAMPLE_REF = SAMPLES_DIR / "comptrace_reference_map.png"
DB_PATH = DATA_DIR / "scans.db"
FRONTEND_DIR = PLATFORM_ROOT / "frontend"

# Sample assets bundled inside workspace
COPY_MOVE_SAMPLES_DIR = DOCAUTH_ROOT / "Copy Move Forgery" / "CopyMoveDetection" / "test_images"
COPY_MOVE_RESULTS_DIR = DOCAUTH_ROOT / "Copy Move Forgery" / "CopyMoveDetection" / "results"
SIGNATURE_DATA_DIR = DOCAUTH_ROOT / "Signature Detection and Analysis" / "data"
SIGNATURE_WEIGHTS_DEFAULT = DOCAUTH_ROOT / "weights" / "siamese_best.pt"
WEBSITE_DESIGN_DIR = DOCAUTH_ROOT / "WebsiteDesign"

# Research artifacts & static datasets
DOCVERIFY_ARTIFACTS_DIR = DOCVERIFY_ROOT / "artifacts"
TAMPER_FIGURES_DIR = TAMPER_ROOT / "docs" / "figures"
SYNTHSCOPE_REPRO_JSON = SYNTHSCOPE_ROOT / "interface" / "backend" / "repro_full.json"
SYNTHSCOPE_PAPERS_JSON = SYNTHSCOPE_ROOT / "interface" / "static" / "conference_papers.json"
SYNTHSCOPE_SUBMISSIONS_DIR = SYNTHSCOPE_ROOT / "benchmark" / "submissions"
SYNTHSCOPE_GEN_RUNS_DIR = SYNTHSCOPE_ROOT / "benchmark" / "generator_runs"
SYNTHSCOPE_REGISTRY_PY = SYNTHSCOPE_ROOT / "interface" / "backend" / "registry.py"

# Deepfake_detection_using_deep_learning-master (workspace folder first, sibling Downloads fallback)
_DEEPFAKE_CANDIDATES = [
    WORKSPACE_ROOT / "Deepfake_detection_using_deep_learning-master" / "Deepfake_detection_using_deep_learning-master",
    Path(r"C:\Users\NEW\Downloads\Deepfake_detection_using_deep_learning-master\Deepfake_detection_using_deep_learning-master"),
]
DEEPFAKE_ROOT = next((p for p in _DEEPFAKE_CANDIDATES if p.exists()), _DEEPFAKE_CANDIDATES[0])
DEEPFAKE_DJANGO_DIR = DEEPFAKE_ROOT / "Django Application"
DEEPFAKE_MODELS_DIR = DEEPFAKE_DJANGO_DIR / "models"
DEEPFAKE_METADATA_CSV = DEEPFAKE_ROOT / "Model Creation" / "labels" / "Gobal_metadata.csv"
DEEPFAKE_ARCH_IMAGE = DEEPFAKE_ROOT / "github_assets" / "System Architecture.png"
DEEPFAKE_SAMPLE_REAL = SAMPLES_DIR / "sample_face_authentic.mp4"
DEEPFAKE_SAMPLE_FAKE = SAMPLES_DIR / "sample_face_deepfake_sim.mp4"
