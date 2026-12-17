"""Print key robustness numbers for RESULTS.md."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "artifacts/logs/robustness/all_models.json").read_text(encoding="utf-8"))

print("| Model | Clean AUC | Worst-case AUC | Gap | Worst perturbation |")
print("|-------|----------:|---------------:|----:|--------------------|")
for k in [
    "baseline_scratch_cnn",
    "baseline_pretrained_cnn",
    "rgb_only_vit",
    "dual_stream",
]:
    r = d[k]
    c = r["clean"]["auc"]
    w = r.get("worst_case") or {}
    print(
        f"| {k} | {c:.4f} | {float(w.get('auc', float('nan'))):.4f} | "
        f"{float(w.get('gap_from_clean', float('nan'))):.4f} | `{w.get('label', '')}` |"
    )

print("\n## dual_stream bottom 8 by AUC")
items = sorted(
    d["dual_stream"]["perturbations"].items(),
    key=lambda kv: float(kv[1].get("auc") or 1.0),
)
for lab, m in items[:8]:
    f1 = m.get("pixel_f1")
    f1s = f"{f1:.3f}" if isinstance(f1, float) and f1 == f1 else "n/a"
    print(f"- {lab}: AUC={m['auc']:.4f} pixel_F1={f1s} dAUC={m.get('delta_auc'):.4f}")
