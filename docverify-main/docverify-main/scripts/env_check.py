#!/usr/bin/env python
"""make env-check — print GPU/VRAM/torch/CUDA and fail loudly on mismatch.

Exit codes:
  0  environment OK for the selected profile
  1  hard failure (missing deps, VRAM below minimum without allow_cpu, etc.)
  2  soft warning treated as failure when DOCVERIFY_STRICT=1
"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

# Ensure src is importable when run as scripts/env_check.py
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _gb(nbytes: int | float) -> float:
    return float(nbytes) / (1024**3)


def main() -> int:
    from docverify.utils.config import load_config, load_dotenv_if_present
    from docverify.utils.seed import seed_everything

    load_dotenv_if_present()
    profile = os.environ.get("DOCVERIFY_PROFILE", "t4")
    strict = os.environ.get("DOCVERIFY_STRICT", "0") == "1"
    seed = int(os.environ.get("DOCVERIFY_SEED", "42"))

    print("=" * 60)
    print("DocVerify environment check")
    print("=" * 60)
    print(f"repo_root       : {REPO_ROOT}")
    print(f"python          : {sys.version.split()[0]} ({sys.executable})")
    print(f"platform        : {platform.platform()}")
    print(f"profile         : {profile}")
    print(f"seed            : {seed}")
    print(f"strict          : {strict}")
    print("-" * 60)

    # --- Secrets / optional credentials (never print values) ---
    def _status(var: str) -> str:
        val = os.environ.get(var, "").strip()
        return "set" if val else "UNSET (using fallback)"

    print(f"HF_TOKEN        : {_status('HF_TOKEN')}")
    print(f"WANDB_API_KEY   : {_status('WANDB_API_KEY')}")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    kaggle_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if kaggle_json.exists() or kaggle_env:
        print("Kaggle creds    : present")
    else:
        print(
            "Kaggle creds    : UNSET "
            "(fallback: place CASIA archive under data/raw/casia2 manually)"
        )
    print("-" * 60)

    errors: list[str] = []
    warnings: list[str] = []

    # --- Config load ---
    try:
        cfg = load_config(profile=profile)
        print(f"config profile  : {cfg.get('name', profile)}")
        print(f"backbone        : {cfg.get('model', {}).get('backbone')}")
        print(f"crop_size       : {cfg.get('model', {}).get('crop_size')}")
        print(f"batch_size      : {cfg.get('train', {}).get('batch_size')}")
        hw = cfg.get("hardware", {})
        target_vram = float(hw.get("target_vram_gb", 6))
        min_vram = float(hw.get("min_vram_gb", 4))
        allow_cpu = bool(hw.get("allow_cpu", True))
    except Exception as exc:  # noqa: BLE001
        print(f"CONFIG ERROR    : {exc}")
        return 1

    # --- Seed (must not throw) ---
    applied = seed_everything(seed)
    print(f"seed_everything : ok (seed={applied})")
    print(f"PYTHONHASHSEED  : {os.environ.get('PYTHONHASHSEED')}")

    # --- NumPy ---
    try:
        import numpy as np

        print(f"numpy           : {np.__version__}")
    except ImportError:
        errors.append("numpy is not installed")
        print("numpy           : MISSING")

    # --- PyYAML ---
    try:
        import yaml  # noqa: F401

        print("PyYAML          : ok")
    except ImportError:
        errors.append("PyYAML is not installed")
        print("PyYAML          : MISSING")

    # --- Torch / CUDA ---
    torch_ok = False
    cuda_ok = False
    vram_gb = 0.0
    try:
        import torch

        print(f"torch           : {torch.__version__}")
        print(f"torch.cuda      : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            cuda_ok = True
            n = torch.cuda.device_count()
            print(f"cuda devices    : {n}")
            for i in range(n):
                props = torch.cuda.get_device_properties(i)
                mem = _gb(props.total_memory)
                print(f"  [{i}] {props.name}")
                print(f"      VRAM      : {mem:.2f} GB")
                print(f"      CC        : {props.major}.{props.minor}")
                if i == 0:
                    vram_gb = mem
            print(f"cuda runtime    : {torch.version.cuda}")
            # smoke alloc
            try:
                x = torch.zeros(1, device="cuda")
                del x
                torch.cuda.empty_cache()
                print("cuda smoke test : ok")
                torch_ok = True
            except Exception as exc:  # noqa: BLE001
                errors.append(f"CUDA allocation failed: {exc}")
                print(f"cuda smoke test : FAIL ({exc})")
        else:
            print("cuda devices    : 0")
            if allow_cpu:
                warnings.append(
                    "CUDA unavailable; profile allows CPU (training will be very slow)."
                )
                torch_ok = True
            else:
                errors.append(
                    f"CUDA required for profile '{profile}' but torch.cuda.is_available() is False"
                )
    except ImportError:
        errors.append("torch is not installed — run: pip install -r requirements.txt")
        print("torch           : MISSING")

    # --- VRAM vs profile ---
    if cuda_ok:
        # 0.25 GB slack absorbs driver-reported vs marketed VRAM differences
        slack = 0.25
        if vram_gb + slack < min_vram:
            msg = (
                f"Detected VRAM {vram_gb:.2f} GB < profile min_vram_gb={min_vram}. "
                f"Lower batch_size or use a smaller profile."
            )
            if allow_cpu:
                warnings.append(msg)
            else:
                errors.append(msg)
        elif vram_gb + slack < target_vram:
            warnings.append(
                f"Detected VRAM {vram_gb:.2f} GB < profile target_vram_gb={target_vram}. "
                f"Profile uses batch_size={cfg.get('train', {}).get('batch_size')} "
                f"and grad_checkpointing — should still fit."
            )
            print(f"vram vs profile : marginal ({vram_gb:.2f} GB, target {target_vram} GB)")
        else:
            print(f"vram vs profile : ok ({vram_gb:.2f} GB >= target {target_vram} GB)")

    # --- Disk free (data root) ---
    data_root = Path(cfg.get("data_root", REPO_ROOT / "data"))
    try:
        import shutil

        usage = shutil.disk_usage(str(data_root if data_root.exists() else REPO_ROOT))
        free_gb = _gb(usage.free)
        print(f"disk free       : {free_gb:.1f} GB (on volume of {data_root})")
        if free_gb < 15:
            warnings.append(
                f"Only {free_gb:.1f} GB free; recommend ≥20 GB for subset datasets."
            )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Could not query disk free space: {exc}")

    # --- Tracking smoke ---
    try:
        from docverify.utils.tracking import create_tracker

        with create_tracker(
            "env_check",
            config={"profile": profile},
            run_name="smoke",
            artifacts_root=cfg.get("artifacts_root"),
            force_local=True,
        ) as tr:
            tr.log({"env_check": 1.0}, step=0)
            tr.log_summary({"env_check_ok": True})
        print("local tracker   : ok")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"local tracker failed: {exc}")
        print(f"local tracker   : FAIL ({exc})")

    print("-" * 60)
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR:   {e}")

    if errors:
        print("=" * 60)
        print("RESULT: FAIL")
        print("=" * 60)
        return 1
    if warnings and strict:
        print("=" * 60)
        print("RESULT: FAIL (strict mode, warnings present)")
        print("=" * 60)
        return 2

    print("=" * 60)
    print("RESULT: OK")
    if warnings:
        print(f"({len(warnings)} warning(s) — non-fatal)")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
