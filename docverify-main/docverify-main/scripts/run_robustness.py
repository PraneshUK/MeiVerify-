#!/usr/bin/env python
"""Thin CLI: run robustness harness + plots."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from docverify.eval.robustness import main as rob_main


if __name__ == "__main__":
    raise SystemExit(rob_main())
