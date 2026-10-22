"""Registering a trained model in models.yaml (``training/register.py``) on a copy of the project's configs."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from raasta.core.config import default_config_dir, load_config
from raasta.training.register import register, thresholds_from_metrics


def configs(tmp_path: Path) -> Path:
    dst = tmp_path / "configs"
    shutil.copytree(default_config_dir(), dst)
    return dst


def run_files(weights: Path, run: str, metrics: dict[str, object] | None) -> Path:
    out = weights / "markings"
    out.mkdir(parents=True)
    (out / f"{run}.pth").write_bytes(b"pth")
    (out / f"{run}.onnx").write_bytes(b"onnx")
    if metrics is not None:
        (out / f"{run}_metrics.json").write_text(json.dumps(metrics))
    return out


def test_register_writes_files_hashes_and_validation_thresholds(tmp_path: Path) -> None:
    cfg_dir, weights = configs(tmp_path), tmp_path / "weights"
    metrics = {"val": {"per_class": {"marking_faded": {"best_f1": {"threshold": 0.31234}}}}}
    out = run_files(weights, "markings_v1", metrics)
    before = (cfg_dir / "models.yaml").read_text(encoding="utf-8")
    written = register(cfg_dir, weights, "markings", out, "markings_v1")
    assert written["onnx_weights"] == "markings/markings_v1.onnx"
    assert written["onnx_sha256"] == hashlib.sha256(b"onnx").hexdigest()
    assert written["thresholds"] == {"marking_faded": 0.312}
    s = load_config(cfg_dir).models.supplements["markings"]
    assert s.onnx_weights == "markings/markings_v1.onnx" and s.weights == "markings/markings_v1.pth"
    assert s.class_conf == {"marking_faded": 0.312} and s.default_conf == pytest.approx(0.312)
    after = (cfg_dir / "models.yaml").read_text(encoding="utf-8")
    # only the markings block changed; every comment is still there
    assert [ln for ln in before.splitlines() if ln.lstrip().startswith("#")] == [
        ln for ln in after.splitlines() if ln.lstrip().startswith("#")
    ]
    block = lambda text: text[text.index("  barrier:") : text.index("  delineator:")]  # noqa: E731
    assert block(before) == block(after)  # other blocks are untouched


def test_register_refuses_missing_files_and_unknown_roles(tmp_path: Path) -> None:
    cfg_dir, weights = configs(tmp_path), tmp_path / "weights"
    out = run_files(weights, "x", None)
    with pytest.raises(FileNotFoundError):
        register(cfg_dir, weights, "markings", out, "missing_run")
    with pytest.raises(ValueError, match=r"no registry\.Z block"):
        register(cfg_dir, weights, "Z", out, "x", detector=False)


def test_thresholds_need_validation_ground_truth() -> None:
    with pytest.raises(ValueError, match="no class"):
        thresholds_from_metrics({"val": {"per_class": {"a": None}}}, ["a"])
