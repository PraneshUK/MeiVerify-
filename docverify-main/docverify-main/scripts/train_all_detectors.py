#!/usr/bin/env python
"""Train all four detector models in order and write a comparison table."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

CONFIGS = [
    "configs/detector/baseline_scratch_cnn.yaml",
    "configs/detector/baseline_pretrained_cnn.yaml",
    "configs/detector/rgb_only_vit.yaml",
    "configs/detector/dual_stream.yaml",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=os.environ.get("DOCVERIFY_PROFILE", "t4"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    from docverify.train.train_detector import train_from_config
    from docverify.utils.config import load_dotenv_if_present

    load_dotenv_if_present()
    results = []
    t0 = time.time()
    for cfg in CONFIGS:
        print("=" * 60)
        print("Training", cfg)
        print("=" * 60)
        r = train_from_config(cfg, profile=args.profile, epochs_override=args.epochs, quick=args.quick)
        results.append(r)

    # Comparison table
    lines = [
        "# Detector comparison (auto-generated)",
        "",
        f"Profile: `{args.profile}`  |  quick={args.quick}  |  wall_total_s={time.time()-t0:.1f}",
        "",
        "| Model | Image AUC | Image AP | Pixel IoU | Pixel F1 | Params (M) | Train time (s) | Epochs |",
        "|-------|----------:|---------:|----------:|---------:|-----------:|---------------:|-------:|",
    ]
    for r in results:
        test = r.get("test", {})
        params_m = r.get("params", {}).get("total", 0) / 1e6
        lines.append(
            "| {exp} | {auc:.4f} | {ap:.4f} | {iou} | {f1} | {pm:.2f} | {tt:.1f} | {ep} |".format(
                exp=r.get("experiment"),
                auc=float(test.get("auc") or float("nan")),
                ap=float(test.get("ap") or float("nan")),
                iou=("%.4f" % test["pixel_iou"]) if test.get("pixel_iou") == test.get("pixel_iou") else "n/a",
                f1=("%.4f" % test["pixel_f1"]) if test.get("pixel_f1") == test.get("pixel_f1") else "n/a",
                pm=params_m,
                tt=float(r.get("train_seconds", 0)),
                ep=int(r.get("epochs_ran", 0)),
            )
        )
    table = "\n".join(lines) + "\n"
    out = REPO / "artifacts" / "logs" / "detector_comparison.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table, encoding="utf-8")
    (REPO / "artifacts" / "logs" / "detector_comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    # Append to RESULTS.md section
    results_md = REPO / "RESULTS.md"
    prev = results_md.read_text(encoding="utf-8") if results_md.exists() else "# Results\n"
    marker = "## Detector comparison"
    block = marker + "\n\n" + table + "\n"
    if marker in prev:
        # replace section roughly
        parts = prev.split(marker)
        # keep before, replace after until next ##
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
    print("Wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
