"""Training entry point (task C4) with a fake Ultralytics: the real library is never imported here."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

from raasta.training.train_detector import (
    TrainSettings,
    per_class_metrics,
    sha256_file,
    train_detector,
)


def fake_metrics(
    present: dict[int, tuple[float, float, float, float]], names: dict[int, str]
) -> SimpleNamespace:
    idx = sorted(present)
    box = SimpleNamespace(
        ap_class_index=np.array(idx), p=np.array([present[i][0] for i in idx]), r=np.array([present[i][1] for i in idx]),
        ap50=np.array([present[i][2] for i in idx]), ap=np.array([present[i][3] for i in idx]),
        mp=0.6, mr=0.5, map50=0.55, map=0.3,
    )  # fmt: skip
    return SimpleNamespace(names=names, box=box)


def test_missing_classes_are_none_not_zero() -> None:
    names = {0: "pothole", 1: "alligator_crack", 2: "ravelling"}
    out = per_class_metrics(
        fake_metrics({0: (0.7, 0.6, 0.65, 0.4), 1: (0.5, 0.4, 0.45, 0.2)}, names)
    )
    assert out["per_class"]["pothole"] == {
        "precision": 0.7,
        "recall": 0.6,
        "ap50": 0.65,
        "ap50_95": 0.4,
    }
    assert (
        out["per_class"]["ravelling"] is None
    )  # no instances in the split: visible, not a fake 0.0
    assert out["overall"] == {"precision": 0.6, "recall": 0.5, "ap50": 0.55, "ap50_95": 0.3}


class FakeYolo:
    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self, path: str) -> None:
        self.path = path

    def train(self, **kw: Any) -> None:
        FakeYolo.calls.append(("train", kw))
        best = Path(kw["project"]) / kw["name"] / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"trained weights")

    def val(self, **kw: Any) -> SimpleNamespace:
        FakeYolo.calls.append(("val", kw))
        return fake_metrics({0: (0.7, 0.6, 0.65, 0.4)}, {0: "pothole", 1: "alligator_crack"})


@pytest.fixture
def fake_ultralytics(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeYolo.calls = []
    mod = ModuleType("ultralytics")
    mod.YOLO = FakeYolo  # type: ignore[attr-defined]
    mod.__version__ = "0-test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    monkeypatch.setitem(sys.modules, "torch", None)  # not installed here: environment() must cope


def test_train_writes_weights_hash_metrics_and_manifest(
    fake_ultralytics: None, tmp_path: Path
) -> None:
    data = tmp_path / "ds" / "data.yaml"
    data.parent.mkdir()
    data.write_text("nc: 2\n")
    (data.parent / "manifest.json").write_text(json.dumps({"name": "rdd", "content_sha256": "abc"}))
    init = tmp_path / "init.pt"
    init.write_bytes(b"start")
    s = TrainSettings(
        data=data,
        init_weights=str(init),
        out_dir=tmp_path / "out",
        run_name="m",
        epochs=3,
        time_hours=0.5,
        seed=7,
    )
    metrics = train_detector(s)
    assert [c[0] for c in FakeYolo.calls] == ["train", "val", "val"]
    train_kw = FakeYolo.calls[0][1]
    assert (
        train_kw["time"] == 0.5
        and train_kw["seed"] == 7
        and train_kw["deterministic"] is True
        and train_kw["epochs"] == 3
    )
    assert [c[1]["split"] for c in FakeYolo.calls[1:]] == ["val", "test"]
    assert (
        FakeYolo.calls[1][1]["conf"] == 0.001
    )  # low threshold for AP; operating points are chosen later
    out = tmp_path / "out"
    assert (out / "m.pt").read_bytes() == b"trained weights"
    assert (out / "m.pt.sha256").read_text().strip() == sha256_file(out / "m.pt")
    assert (
        metrics["val"]["per_class"]["alligator_crack"] is None
        and metrics["test"]["overall"]["ap50"] == 0.55
    )
    manifest = json.loads((out / "m_manifest.json").read_text())
    assert manifest["weights_sha256"] == sha256_file(out / "m.pt") and manifest[
        "init_weights_sha256"
    ] == sha256_file(init)
    assert (
        manifest["dataset_manifests"][0]["content_sha256"] == "abc"
        and manifest["environment"]["gpu"] is None
    )
    assert json.loads((out / "m_metrics.json").read_text())["run"] == "m"


def test_a_named_pretrained_start_has_no_local_hash(fake_ultralytics: None, tmp_path: Path) -> None:
    data = tmp_path / "data.yaml"
    data.write_text("nc: 2\n")
    train_detector(
        TrainSettings(data=data, init_weights="yolov8s.pt", out_dir=tmp_path / "o", run_name="r")
    )
    assert (
        json.loads((tmp_path / "o" / "r_manifest.json").read_text())["init_weights_sha256"] is None
    )


def test_missing_best_checkpoint_is_an_error(
    fake_ultralytics: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeYolo, "train", lambda self, **kw: None)
    data = tmp_path / "data.yaml"
    data.write_text("nc: 2\n")
    with pytest.raises(FileNotFoundError, match=r"best\.pt"):
        train_detector(
            TrainSettings(data=data, init_weights="x.pt", out_dir=tmp_path / "o", run_name="r")
        )
