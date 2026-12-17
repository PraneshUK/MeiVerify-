#!/usr/bin/env python
"""Phase 1: acquire/build authentic docs, synthesize tampers, stats + grid + probe."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare DocVerify datasets")
    parser.add_argument("--profile", default=os.environ.get("DOCVERIFY_PROFILE", "t4"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Tiny subset for pipeline smoke (train=200,val=40,test=40)",
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--n-authentic", type=int, default=None, help="Procedural authentic docs")
    args = parser.parse_args()

    from docverify.utils.config import load_config, load_dotenv_if_present
    from docverify.utils.logging import get_logger
    from docverify.utils.seed import seed_everything

    load_dotenv_if_present()
    cfg = load_config(profile=args.profile)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    seed_everything(seed)
    log = get_logger("prepare_data")

    data_root = Path(cfg["data_root"])
    artifacts = Path(cfg["artifacts_root"])
    data_cfg = cfg.get("data", {})

    if not args.skip_download:
        from docverify.data.download import try_download_casia, try_download_hf_docs

        try_download_casia(data_root)
        try_download_hf_docs(data_root, max_per_source=100)

    # Authentic corpus
    from docverify.data.authentic_docs import build_authentic_corpus

    n_auth = args.n_authentic
    if n_auth is None:
        n_auth = int(data_cfg.get("max_authentic_docs") or 800)
        if args.quick:
            n_auth = 80
    # Cap for t4 local machine speed
    if args.profile == "t4" and not args.quick:
        n_auth = min(n_auth, 600)

    log.info("Building authentic corpus (n_procedural=%d)...", n_auth)
    records = build_authentic_corpus(
        data_root,
        n_procedural=n_auth,
        seed=seed,
        size=(900, 1200),
        max_external=300,
    )

    # Synthetic generation sizes
    if args.quick:
        n_per_split = {"train": 200, "val": 40, "test": 40}
    else:
        n_per_split = dict(data_cfg.get("synthetic_per_split") or {})
        # Scale down slightly for 6GB local iteration if still large
        if args.profile == "t4":
            n_per_split = {
                "train": min(int(n_per_split.get("train", 3000)), 2000),
                "val": min(int(n_per_split.get("val", 500)), 400),
                "test": min(int(n_per_split.get("test", 500)), 400),
            }

    from docverify.data.synthesize import generate_dataset

    log.info("Generating synthetic dataset: %s", n_per_split)
    summary = generate_dataset(
        authentic_records=records,
        out_root=data_root,
        n_per_split=n_per_split,
        seed=seed,
        tamper_fraction=0.5,
        quality_range=(40, 95),
        text_replace_min_frac=0.25,
    )
    log.info("Summary: %s", summary)

    from docverify.data.download import integrity_check_processed

    integrity = integrity_check_processed(data_root)
    log.info("Integrity: %s", integrity)
    if not integrity["ok"]:
        log.error("Integrity check failed")
        return 1

    from docverify.data.datasets import assert_no_doc_overlap, get_split_doc_ids

    split_ids = get_split_doc_ids(data_root)
    try:
        assert_no_doc_overlap(split_ids)
        log.info("Split integrity: zero document-ID overlap")
    except AssertionError as exc:
        # Tiny procedural sets may re-use if n docs < splits — warn hard
        log.error("Split overlap: %s", exc)
        return 1

    from docverify.data.stats_report import plot_dataset_stats, plot_sample_grid

    fig_dir = artifacts / "figures"
    stats_path = plot_dataset_stats(data_root, fig_dir / "dataset_stats.png")
    grid_path = plot_sample_grid(data_root, fig_dir / "synthetic_sample_grid.png", n=16, seed=seed)
    log.info("Figures: %s , %s", stats_path, grid_path)

    from docverify.data.shortcut_probe import run_shortcut_probe

    probe = run_shortcut_probe(data_root, split="train", max_samples=1200, seed=seed)
    log.info("Shortcut probe: AUC=%.4f — %s", probe.get("auc", float("nan")), probe.get("verdict"))

    # Append probe pointer for RESULTS.md later
    probe_note = artifacts / "logs" / "phase1_shortcut_probe.json"
    probe_note.parent.mkdir(parents=True, exist_ok=True)
    import json

    probe_note.write_text(json.dumps(probe, indent=2), encoding="utf-8")

    print("=" * 60)
    print("Phase 1 complete")
    print(f"  dataset_stats : {stats_path}")
    print(f"  sample_grid   : {grid_path}")
    print(f"  shortcut AUC  : {probe.get('auc')} ({probe.get('verdict')})")
    print("=" * 60)
    print("GATE: Inspect the sample grid. If manipulations look like hard rectangles,")
    print("      say so — we iterate the generator before Phase 2 training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
