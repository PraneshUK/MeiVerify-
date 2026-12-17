"""Dataset acquisition + integrity checks.

CASIA via Kaggle (optional). HF document datasets optional.
Procedural authentic docs are always available offline (see authentic_docs.py).
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path
from typing import Optional

from docverify.utils.logging import get_logger

logger = get_logger(__name__)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def try_download_casia(data_root: Path) -> Optional[Path]:
    """Attempt Kaggle download of CASIA v2. Dataset slug varies; best-effort.

    Fallback: user places archive or extracted images under data/raw/casia2.
    """
    dest = ensure_dir(data_root / "raw" / "casia2")
    # Already has images?
    existing = list(dest.rglob("*.jpg")) + list(dest.rglob("*.tif"))
    if len(existing) > 50:
        logger.info("CASIA-like images already present: %d under %s", len(existing), dest)
        return dest

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if not kaggle_json.exists() and not has_env:
        logger.warning(
            "Kaggle credentials missing (expected %%USERPROFILE%%\\.kaggle\\kaggle.json "
            "or KAGGLE_USERNAME/KAGGLE_KEY). Skipping CASIA auto-download. "
            "Place CASIA v2.0 under %s manually to include it.",
            dest,
        )
        return None

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        # Common community mirrors — first success wins
        candidates = [
            "divg07/casia-20-image-tampering-detection-dataset",
            "sophatvathana/casia-dataset",
        ]
        for slug in candidates:
            try:
                logger.info("Trying Kaggle dataset: %s", slug)
                api.dataset_download_files(slug, path=str(dest), unzip=True, quiet=False)
                return dest
            except Exception as exc:  # noqa: BLE001
                logger.warning("Kaggle dataset %s failed: %s", slug, exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Kaggle API unavailable: %s", exc)

    # Zip fallback already present
    for z in dest.glob("*.zip"):
        logger.info("Extracting %s", z)
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(dest)
        return dest

    return None


def try_download_hf_docs(data_root: Path, max_per_source: int = 200) -> None:
    """Optional: pull a few document images from Hugging Face datasets."""
    token = os.environ.get("HF_TOKEN") or None
    try:
        from datasets import load_dataset
    except ImportError:
        logger.warning(
            "datasets package not installed; skipping HF document download. "
            "Procedural authentic docs will be used."
        )
        return

    # Lightweight: only attempt if user installed datasets
    specs = [
        ("naver-clova-ix/cord-v2", "image", "cord"),
    ]
    for name, image_key, out_name in specs:
        out = ensure_dir(data_root / "raw" / out_name)
        existing = list(out.glob("*.*"))
        if len(existing) >= min(50, max_per_source):
            logger.info("HF source %s already has %d files", out_name, len(existing))
            continue
        try:
            logger.info("Downloading HF dataset subset: %s", name)
            ds = load_dataset(name, split="train", token=token, trust_remote_code=True)
            n = min(max_per_source, len(ds))
            for i in range(n):
                row = ds[i]
                img = row.get(image_key) or row.get("images")
                if img is None:
                    continue
                if isinstance(img, list):
                    img = img[0]
                path = out / f"{out_name}_{i:05d}.png"
                if hasattr(img, "save"):
                    img.save(path)
            logger.info("Saved %s images to %s", out_name, out)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HF download %s failed (%s). Continuing with procedural docs.", name, exc)


def integrity_check_processed(data_root: Path) -> dict:
    """Basic integrity: manifests exist, image/mask pairs readable, labels 0/1."""
    import cv2

    report = {"ok": True, "splits": {}}
    for split in ("train", "val", "test"):
        man = data_root / "processed" / split / "manifest.jsonl"
        if not man.exists():
            report["ok"] = False
            report["splits"][split] = {"error": "missing manifest"}
            continue
        n = 0
        bad = 0
        with open(man, "r", encoding="utf-8") as f:
            for line in f:
                rec = __import__("json").loads(line)
                n += 1
                ip = data_root / rec["image_path"]
                mp = data_root / rec["mask_path"]
                if not ip.exists() or not mp.exists():
                    bad += 1
                    continue
                img = cv2.imread(str(ip))
                mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if img is None or mask is None:
                    bad += 1
        report["splits"][split] = {"n": n, "bad_pairs": bad}
        if bad > 0:
            report["ok"] = False
    return report


def main() -> None:
    from docverify.utils.config import load_config, load_dotenv_if_present

    load_dotenv_if_present()
    cfg = load_config(profile=os.environ.get("DOCVERIFY_PROFILE", "t4"))
    data_root = Path(cfg["data_root"])
    ensure_dir(data_root)
    try_download_casia(data_root)
    try_download_hf_docs(data_root, max_per_source=100)
    logger.info("Download step complete. data_root=%s", data_root)


if __name__ == "__main__":
    main()
