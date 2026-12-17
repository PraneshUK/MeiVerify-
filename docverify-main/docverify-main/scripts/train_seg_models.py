#!/usr/bin/env python
"""Retrain RGB-only + dual-stream after Phase-2 fix pass; refresh comparison table."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

CONFIGS = [
    "configs/detector/rgb_only_vit.yaml",
    "configs/detector/dual_stream.yaml",
]


def _load_result(exp: str) -> dict | None:
    p = REPO / "artifacts" / "logs" / exp / "result.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def write_comparison(results: list[dict], profile: str, note: str = "") -> Path:
    lines = [
        "# Detector comparison (auto-generated)",
        "",
        f"Profile: `{profile}`  |  {note}  |  wall_s={time.time():.0f}",
        "",
        "| Model | Image AUC | Image AP | Pixel IoU | Pixel F1 | Params (M) | Train time (s) | Epochs |",
        "|-------|----------:|---------:|----------:|---------:|-----------:|---------------:|-------:|",
    ]
    for r in results:
        test = r.get("test", {})
        params_m = r.get("params", {}).get("total", 0) / 1e6
        iou = test.get("pixel_iou")
        f1 = test.get("pixel_f1")
        lines.append(
            "| {exp} | {auc:.4f} | {ap:.4f} | {iou} | {f1} | {pm:.2f} | {tt:.1f} | {ep} |".format(
                exp=r.get("experiment"),
                auc=float(test.get("auc") or float("nan")),
                ap=float(test.get("ap") or float("nan")),
                iou=("%.4f" % iou) if iou == iou and iou is not None else "n/a",
                f1=("%.4f" % f1) if f1 == f1 and f1 is not None else "n/a",
                pm=params_m,
                tt=float(r.get("train_seconds", 0)),
                ep=int(r.get("epochs_ran", 0)),
            )
        )
    table = "\n".join(lines) + "\n"
    out = REPO / "artifacts" / "logs" / "detector_comparison.md"
    out.write_text(table, encoding="utf-8")
    (REPO / "artifacts" / "logs" / "detector_comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    results_md = REPO / "RESULTS.md"
    prev = results_md.read_text(encoding="utf-8") if results_md.exists() else "# Results\n"
    marker = "## Detector comparison"
    block = marker + "\n\n" + table + "\n"
    if marker in prev:
        parts = prev.split(marker)
        rest = parts[1]
        if "\n## " in rest:
            rest = "\n## " + rest.split("\n## ", 1)[1]
            prev = parts[0] + block + rest
        else:
            prev = parts[0] + block
    else:
        prev = prev.rstrip() + "\n\n" + block
    results_md.write_text(prev, encoding="utf-8")
    print(table)
    return out


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=os.environ.get("DOCVERIFY_PROFILE", "t4"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--include-baselines", action="store_true")
    args = parser.parse_args()

    from docverify.train.train_detector import train_from_config
    from docverify.utils.config import load_dotenv_if_present

    load_dotenv_if_present()
    t0 = time.time()
    results = []

    if args.include_baselines:
        for cfg in (
            "configs/detector/baseline_scratch_cnn.yaml",
            "configs/detector/baseline_pretrained_cnn.yaml",
        ):
            results.append(
                train_from_config(cfg, profile=args.profile, epochs_override=args.epochs)
            )
    else:
        # Keep prior baseline numbers if present
        for exp in ("baseline_scratch_cnn", "baseline_pretrained_cnn"):
            r = _load_result(exp)
            if r:
                results.append(r)

    for cfg in CONFIGS:
        print("=" * 60)
        print("Training", cfg)
        r = train_from_config(cfg, profile=args.profile, epochs_override=args.epochs)
        results.append(r)

    write_comparison(
        results,
        args.profile,
        note=f"seg-fix retrain epochs={args.epochs} elapsed={time.time()-t0:.0f}s",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
