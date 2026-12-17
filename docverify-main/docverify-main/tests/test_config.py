"""Config loader merges profile + task yaml correctly."""

from __future__ import annotations

from docverify.utils.config import load_config, merge_configs


def test_load_t4_profile():
    cfg = load_config(profile="t4")
    assert cfg["name"] == "t4"
    assert cfg["model"]["crop_size"] == 384
    assert cfg["train"]["batch_size"] == 2
    assert "seed" in cfg


def test_merge_detector_config():
    cfg = load_config(
        config_path="configs/detector/dual_stream.yaml",
        profile="t4",
    )
    assert cfg["experiment"] == "dual_stream"
    assert cfg["model"]["noise_stream"] is True
    # profile backbone retained / available
    assert cfg["model"]["crop_size"] == 384
    assert cfg["model"]["backbone"] == "swin_tiny_patch4_window7_224"


def test_merge_configs_override():
    base = {"a": 1, "nested": {"x": 1, "y": 2}}
    over = {"nested": {"y": 9}, "b": 3}
    out = merge_configs(base, over)
    assert out == {"a": 1, "nested": {"x": 1, "y": 9}, "b": 3}
