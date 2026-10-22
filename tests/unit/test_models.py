"""Model registry (task C3; commercial rebuild plan): ONNX-only backends, hashes, roles and classes. No weights are
needed: backends are replaced by fakes."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from raasta.core.config import Config, ModelEntry, default_config_dir, load_config
from raasta.models import registry
from raasta.models.base import thresholds
from raasta.models.onnx_backend import nms
from raasta.models.registry import (
    ModelError,
    class_thresholds,
    expected_classes,
    load_classifier,
    load_detector,
    model_version,
)

CLASSES = ["pothole", "alligator_crack"]


@pytest.fixture(scope="module")
def base_cfg() -> Config:
    return load_config(default_config_dir())


def cfg_with(base: Config, role: str, **update: Any) -> Config:
    entry = base.models.registry[role].model_copy(update=update)  # type: ignore[index]
    models = base.models.model_copy(update={"registry": {**base.models.registry, role: entry}})
    return base.model_copy(update={"models": models})


def onnx_file(tmp_path: Path, content: bytes = b"onnx") -> tuple[str, str]:
    (tmp_path / "m.onnx").write_bytes(content)
    return "m.onnx", hashlib.sha256(content).hexdigest()


def test_thresholds_fall_back_to_default() -> None:
    assert thresholds(CLASSES, {"pothole": 0.6}, 0.25) == {"pothole": 0.6, "alligator_crack": 0.25}


def test_nms_is_class_aware_and_deterministic() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], dtype=float)
    scores = np.array([0.9, 0.9, 0.9])
    assert nms(boxes, scores, np.array([0, 0, 1]), 0.5) == [
        0,
        2,
    ]  # tie to the lower index; other class kept


def test_missing_onnx_bad_hash_and_wrong_role(base_cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="no onnx_weights set"):
        load_classifier("D", base_cfg, tmp_path)  # D has no model yet
    rel, digest = onnx_file(tmp_path)
    with pytest.raises(ModelError, match="does not exist"):
        load_detector(
            "A", cfg_with(base_cfg, "A", onnx_weights="nope.onnx", onnx_sha256=digest), tmp_path
        )
    with pytest.raises(ModelError, match="sha256 mismatch"):
        load_detector(
            "A", cfg_with(base_cfg, "A", onnx_weights=rel, onnx_sha256="0" * 64), tmp_path
        )
    with pytest.raises(ModelError, match="not a detector role"):
        load_detector("C", base_cfg, tmp_path)
    with pytest.raises(ModelError, match="not a classifier role"):
        load_classifier("A", base_cfg, tmp_path)


def test_config_refuses_backends_that_cannot_serve_the_task() -> None:
    with pytest.raises(ValueError, match="cannot serve"):
        ModelEntry(task="classify", backend="rfdetr", default_conf=0.0, licence_tier="production")
    with pytest.raises(ValueError, match="cannot serve"):
        ModelEntry(task="detect", backend="dinov2", default_conf=0.2, licence_tier="production")
    with pytest.raises(ValueError, match="onnx_sha256 is required"):
        ModelEntry(task="detect", backend="rfdetr", default_conf=0.2, licence_tier="production",
                   onnx_weights="a.onnx")  # fmt: skip
    with pytest.raises(ValueError):
        ModelEntry(
            task="detect", backend="ultralytics", default_conf=0.2, licence_tier="production"
        )  # type: ignore[arg-type]


def test_registry_loads_through_a_registered_backend_and_versions_by_onnx_hash(
    base_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rel, digest = onnx_file(tmp_path)
    seen: dict[str, Any] = {}

    def factory(role: str, entry: Any, p: Path, names: list[str], version: str) -> Any:
        seen.update(role=role, path=p, names=names, version=version, tier=entry.licence_tier)
        return SimpleNamespace(name=role, version=version, classes=names)

    monkeypatch.setitem(registry.BACKENDS, ("rfdetr", "detect"), factory)
    cfg = cfg_with(base_cfg, "A", onnx_weights=rel, onnx_sha256=digest)
    det = load_detector("A", cfg, tmp_path)
    assert (
        det.version == f"A-{digest[:8]}" == model_version("A", cfg)
        and seen["path"] == tmp_path / rel
    )
    assert seen["names"] == base_cfg.taxonomy.model_a.classes and seen["tier"] == "production"


def test_classifier_goes_through_the_dinov2_backend(
    base_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rel, digest = onnx_file(tmp_path)
    monkeypatch.setitem(
        registry.BACKENDS, ("dinov2", "classify"),
        lambda role, e, p, labels, version: SimpleNamespace(name=role, version=version, labels=labels),
    )  # fmt: skip
    clf = load_classifier(
        "C", cfg_with(base_cfg, "C", onnx_weights=rel, onnx_sha256=digest), tmp_path
    )
    assert clf.labels == base_cfg.taxonomy.sign_types and clf.version == f"C-{digest[:8]}"


def test_every_configured_model_is_commercially_licensed(base_cfg: Config) -> None:
    m = base_cfg.models
    tiers = [e.licence_tier for e in m.registry.values()] + [
        s.licence_tier for s in m.supplements.values()
    ]
    assert set(tiers) == {"production"} and m.blur.licence_tier == "production"
    assert m.vehicle_mask is not None and m.vehicle_mask.licence_tier == "production"
    assert {e.backend for e in m.registry.values()} | {
        s.backend for s in m.supplements.values()
    } <= {"rfdetr", "dinov2"}


def test_expected_classes_and_class_thresholds(base_cfg: Config) -> None:
    assert expected_classes("B", base_cfg) == base_cfg.taxonomy.model_b.classes
    assert set(expected_classes("D", base_cfg)) == set(base_cfg.taxonomy.sign_condition) | set(
        base_cfg.taxonomy.barrier_condition
    )
    thr = class_thresholds("B", cfg_with(base_cfg, "B", class_conf={"delineator": 0.1}))
    assert (
        thr["delineator"] == 0.1
        and thr["traffic_sign"] == base_cfg.models.registry["B"].default_conf
    )
