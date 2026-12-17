"""Split integrity: zero source-document overlap across train/val/test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docverify.data.datasets import assert_no_doc_overlap


def test_assert_no_doc_overlap_ok():
    assert_no_doc_overlap({"train": ["a", "b"], "val": ["c"], "test": ["d"]})


def test_assert_no_doc_overlap_fails():
    with pytest.raises(AssertionError):
        assert_no_doc_overlap({"train": ["a", "b"], "val": ["b"], "test": ["c"]})


def test_processed_splits_if_present():
    root = Path(__file__).resolve().parents[1] / "data" / "processed" / "split_doc_ids.json"
    if not root.exists():
        pytest.skip("processed data not built yet")
    ids = json.loads(root.read_text(encoding="utf-8"))
    assert_no_doc_overlap(ids)
