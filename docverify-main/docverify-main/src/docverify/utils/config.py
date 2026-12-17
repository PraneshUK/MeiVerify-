"""YAML config loading with profile merge and env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

from docverify.utils.logging import get_logger

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base (override wins)."""
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        # Try relative to CWD, then repo root
        candidates = [Path.cwd() / path, REPO_ROOT / path]
        for c in candidates:
            if c.exists():
                path = c
                break
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for cfg in configs:
        if cfg:
            merged = _deep_merge(merged, cfg)
    return merged


def resolve_profile(profile: Optional[str] = None) -> str:
    return profile or os.environ.get("DOCVERIFY_PROFILE", "t4")


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    profile: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load experiment config = profile defaults ⊕ model/task config ⊕ overrides.

    Profile sets batch size, resolution, subset sizes, backbone.
    Task config (detector/vlm/robustness) supplies architecture and training knobs.
    """
    profile_name = resolve_profile(profile)
    profile_path = REPO_ROOT / "configs" / "profiles" / f"{profile_name}.yaml"
    if not profile_path.exists():
        raise FileNotFoundError(
            f"Unknown profile '{profile_name}'. Expected one of: "
            f"{[p.stem for p in (REPO_ROOT / 'configs' / 'profiles').glob('*.yaml')]}"
        )

    parts: List[Dict[str, Any]] = [load_yaml(profile_path)]
    if config_path is not None:
        parts.append(load_yaml(config_path))
    if overrides:
        parts.append(overrides)

    cfg = merge_configs(*parts)
    cfg.setdefault("profile", profile_name)
    cfg.setdefault("seed", int(os.environ.get("DOCVERIFY_SEED", "42")))
    cfg.setdefault(
        "data_root",
        os.environ.get("DOCVERIFY_DATA_ROOT", str(REPO_ROOT / "data")),
    )
    cfg.setdefault(
        "artifacts_root",
        os.environ.get("DOCVERIFY_ARTIFACTS_ROOT", str(REPO_ROOT / "artifacts")),
    )
    return cfg


def load_dotenv_if_present(path: Optional[Union[str, Path]] = None) -> None:
    """Load .env from repo root if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    env_path = Path(path) if path else REPO_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
        logger.debug("Loaded environment from %s", env_path)
