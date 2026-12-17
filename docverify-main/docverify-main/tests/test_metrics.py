"""Metrics against hand-computed fixtures."""

from __future__ import annotations

import numpy as np

from docverify.eval.metrics import binary_f1, binary_iou, image_auc_ap


def test_iou_perfect():
    a = np.array([[1, 1], [0, 0]], dtype=np.float32)
    assert abs(binary_iou(a, a) - 1.0) < 1e-6


def test_iou_none():
    p = np.zeros((2, 2), dtype=np.float32)
    t = np.zeros((2, 2), dtype=np.float32)
    assert abs(binary_iou(p, t) - 1.0) < 1e-6


def test_f1_known():
    # pred: 1 1 0 0  target: 1 0 1 0  → tp=1 fp=1 fn=1 → f1=0.5
    p = np.array([1, 1, 0, 0], dtype=np.float32)
    t = np.array([1, 0, 1, 0], dtype=np.float32)
    assert abs(binary_f1(p, t) - 0.5) < 1e-6


def test_auc_perfect():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    m = image_auc_ap(scores, labels)
    assert abs(m["auc"] - 1.0) < 1e-6
