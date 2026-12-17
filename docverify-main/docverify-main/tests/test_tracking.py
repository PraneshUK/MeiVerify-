"""Local tracker writes CSV and summary."""

from __future__ import annotations

import json
from pathlib import Path

from docverify.utils.tracking import LocalTracker, create_tracker


def test_local_tracker_writes(tmp_path: Path):
    run_dir = tmp_path / "run"
    with LocalTracker(run_dir, config={"x": 1}, run_name="t") as tr:
        tr.log({"loss": 0.5, "acc": 0.1}, step=0)
        tr.log({"loss": 0.4}, step=1)
        tr.log_summary({"best_acc": 0.1})

    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "config.json").exists()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["best_acc"] == 0.1


def test_create_tracker_force_local(tmp_path: Path):
    tr = create_tracker(
        "unit",
        config={},
        run_name="r",
        artifacts_root=tmp_path,
        force_local=True,
    )
    tr.log({"a": 1})
    tr.finish()
    # some run dir under logs/unit/
    logs = list((tmp_path / "logs" / "unit").glob("*"))
    assert logs
