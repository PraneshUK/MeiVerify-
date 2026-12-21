"""Live loader for benchmarks, model registries, robustness logs, figures, and 284 conference papers across all 5 repos."""

from __future__ import annotations

import functools
import json
import math
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

from backend.config import (
    DOCVERIFY_ARTIFACTS_DIR,
    SYNTHSCOPE_GEN_RUNS_DIR,
    SYNTHSCOPE_PAPERS_JSON,
    SYNTHSCOPE_REGISTRY_PY,
    SYNTHSCOPE_REPRO_JSON,
    SYNTHSCOPE_ROOT,
    SYNTHSCOPE_SUBMISSIONS_DIR,
    TAMPER_FIGURES_DIR,
)


def _sanitize(obj: Any) -> Any:
    """Replace NaN/Inf floats with None so Starlette JSONResponse serializes cleanly."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return _sanitize(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return default


def _ckpt_exists(ckpt_name: str | None) -> bool:
    if not ckpt_name:
        return False
    ckpt_dir = Path(os.getenv("SYNTHSCOPE_CKPT_DIR", Path.home() / ".cache" / "synthscope" / "checkpoints"))
    return (ckpt_dir / ckpt_name).exists()


@functools.lru_cache(maxsize=1)
def load_synthscope_registry() -> Dict[str, Any]:
    """Load all 46 SynthScope ModelSpecs, DETECTOR_LINKS, INPUT_NOTES, REPRO without requiring heavy DL deps."""
    if not SYNTHSCOPE_REGISTRY_PY.exists():
        return {"models": [], "repro_full": {}}

    # Create lightweight stub modules so registry.py executes cleanly for metadata inspection
    dummy_mods: Dict[str, types.ModuleType] = {}
    saved_mods: Dict[str, Any] = {}

    class _StubAttr:
        def __init__(self, name: str = "stub") -> None:
            self._name = name

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return {"_stub": self._name, "kwargs": kwargs}

        def __getattr__(self, item: str) -> Any:
            return _StubAttr(item)

    def _make_stub(mod_name: str) -> types.ModuleType:
        m = types.ModuleType(mod_name)
        m.__dict__["__getattr__"] = lambda item: _StubAttr(item)
        return m

    stub_names = [
        "omegaconf",
        "models",
        "models.image",
        "models.image.adb_full",
        "models.image.adb_full.adb_full",
        "models.image.adb_vlm",
        "models.image.adb_vlm.adb_vlm",
        "models.image.fakevlm",
        "models.image.fakevlm.fakevlm",
        "models.image.veritaspp",
        "models.image.veritaspp.veritaspp",
        "models.video",
        "models.video.wevis",
        "models.video.wevis.wevis",
        "models.vlm",
        "models.vlm.vlm",
        "transformations",
    ]
    for name in stub_names:
        saved_mods[name] = sys.modules.get(name)
        m = _make_stub(name)
        if name == "omegaconf":
            m.OmegaConf = types.SimpleNamespace(load=lambda p: types.SimpleNamespace(eval_transform_list=[]))
        elif name == "transformations":
            m.IMAGENET_MEAN = (0.485, 0.456, 0.406)
            m.IMAGENET_STD = (0.229, 0.224, 0.225)
            m.AIGITransformations = lambda lst: lst
        else:
            for attr in ("ADB_FULL", "FusionConfig", "ADB_VLM", "FAKEVLM", "VERITASPP", "WEVIS", "WeVisConfig", "VLMConfig"):
                setattr(m, attr, _StubAttr(attr))
        sys.modules[name] = m
        dummy_mods[name] = m

    try:
        resolved = SYNTHSCOPE_REGISTRY_PY.resolve()
        if SYNTHSCOPE_ROOT.resolve() not in resolved.parents:
            raise ValueError("Registry path escapes SynthScope root.")
        code = resolved.read_text(encoding="utf-8")
        ns: Dict[str, Any] = {"__file__": str(resolved)}
        exec(compile(code, str(resolved), "exec"), ns)
        models_dict = ns.get("MODELS", {})
        repro = ns.get("REPRO", {})
        repro_full = ns.get("REPRO_FULL", {})
        links = ns.get("DETECTOR_LINKS", {})
        input_note_fn = ns.get("input_note")

        items = []
        for key, spec in models_dict.items():
            ckpt = getattr(spec, "checkpoint", None)
            ckpt_kind = getattr(spec, "ckpt_kind", "synthscope")
            available = ckpt_kind == "none" or _ckpt_exists(ckpt)
            in_note = input_note_fn(spec) if callable(input_note_fn) else {}
            items.append(
                {
                    "key": key,
                    "name": getattr(spec, "name", key),
                    "paper": getattr(spec, "paper", ""),
                    "modality": getattr(spec, "modality", "image"),
                    "predict_kind": getattr(spec, "predict_kind", "bce"),
                    "weights": getattr(spec, "weights", "synthscope"),
                    "ckpt_kind": ckpt_kind,
                    "checkpoint": ckpt,
                    "checkpoint_present": available,
                    "interpret": getattr(spec, "interpret", None),
                    "native_res": bool(getattr(spec, "native_res", False)),
                    "notes": getattr(spec, "notes", ""),
                    "links": links.get(key, {}),
                    "input_note": in_note,
                    "repro": repro.get(key),
                }
            )
        return _sanitize({"models": items, "repro_full": repro_full})
    except Exception as exc:
        return {"models": [], "repro_full": {}, "error": str(exc)}
    finally:
        for name in stub_names:
            if saved_mods[name] is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = saved_mods[name]


@functools.lru_cache(maxsize=1)
def load_synthscope_benchmarks() -> Dict[str, Any]:
    """Load SynthScope standardized submissions + modern generator runs."""
    submissions: List[Dict[str, Any]] = []
    if SYNTHSCOPE_SUBMISSIONS_DIR.exists():
        for p in sorted(SYNTHSCOPE_SUBMISSIONS_DIR.glob("*.json")):
            data = _read_json_safe(p)
            if isinstance(data, dict):
                data["id"] = p.stem
                submissions.append(data)

    generator_runs: List[Dict[str, Any]] = []
    if SYNTHSCOPE_GEN_RUNS_DIR.exists():
        for d in sorted(SYNTHSCOPE_GEN_RUNS_DIR.iterdir()):
            if not d.is_dir() or d.name.startswith("_") or d.name == "reference":
                continue
            res = _read_json_safe(d / "results.json")
            manifest = _read_json_safe(d / "manifest.json", {})
            if isinstance(res, list):
                generator_runs.append(
                    {
                        "generator": d.name,
                        "label": manifest.get("label", d.name.replace("_", " ").title()),
                        "count": manifest.get("count"),
                        "results": res,
                    }
                )
    return _sanitize({"submissions": submissions, "generator_runs": generator_runs})


@functools.lru_cache(maxsize=1)
def load_conference_papers() -> Dict[str, Any]:
    data = _read_json_safe(SYNTHSCOPE_PAPERS_JSON, {"papers": [], "venues": [], "tags": []})
    return data


@functools.lru_cache(maxsize=1)
def load_docverify_benchmarks() -> Dict[str, Any]:
    """Load DocVerify detector comparisons, robustness matrix, shortcut probe, and failure stats."""
    logs_dir = DOCVERIFY_ARTIFACTS_DIR / "logs"
    comparison = _read_json_safe(logs_dir / "detector_comparison.json", [])
    robustness = _read_json_safe(logs_dir / "robustness" / "all_models.json", {})
    shortcut = _read_json_safe(logs_dir / "phase1_shortcut_probe.json", {})
    failures = _read_json_safe(logs_dir / "failure_stats.json", {})

    figures = []
    for folder_tag, base in (("docverify", DOCVERIFY_ARTIFACTS_DIR / "figures"), ("doc_tampering", TAMPER_FIGURES_DIR)):
        if base.exists():
            for p in sorted(base.rglob("*.png")):
                rel = p.relative_to(base).as_posix()
                figures.append(
                    {
                        "source": folder_tag,
                        "name": p.stem.replace("_", " ").title(),
                        "rel_path": f"{folder_tag}/{rel}",
                        "url": f"/api/artifacts/figure/{folder_tag}/{rel}",
                    }
                )

    return _sanitize(
        {
            "detector_comparison": comparison,
            "robustness": robustness,
            "shortcut_probe": shortcut,
            "failure_stats": failures,
            "figures": figures,
        }
    )
