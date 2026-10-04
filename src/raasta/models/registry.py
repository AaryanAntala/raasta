"""Model registry: roles A-E from ``configs/models.yaml`` to loaded detectors and classifiers (task C3).

Loading checks, in this order: the weights path is set and exists, the sha256 (when set) matches, and
the model's own class list equals the taxonomy for its role, so a mismatched model fails loudly
instead of mislabelling objects. Weights are never in git (``data/weights/``). A backend is a
function from ``(role, entry, path, classes_or_labels, version)`` to a model; tests register their own.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from raasta.core.config import Config, ModelEntry
from raasta.models.base import CropClassifier, Detector

Factory = Callable[[str, ModelEntry, Path, list[str], str], Any]


class ModelError(RuntimeError):
    """A model cannot be loaded (missing weights, wrong hash, wrong classes, unknown backend)."""


def _ultralytics_detector(
    role: str, e: ModelEntry, path: Path, names: list[str], version: str
) -> Any:
    from raasta.models.ultralytics_backend import UltralyticsDetector, model_names

    det = UltralyticsDetector(
        role, path, names, version, default_conf=e.default_conf, imgsz=e.imgsz, nms_iou=e.nms_iou,
        max_det=e.max_det, batch=e.batch, half=e.half,
    )  # fmt: skip
    _check_classes(role, model_names(det.model), names)
    return det


def _ultralytics_classifier(
    role: str, e: ModelEntry, path: Path, labels: list[str], version: str
) -> Any:
    from raasta.models.ultralytics_backend import UltralyticsClassifier, model_names

    clf = UltralyticsClassifier(
        role, path, labels, version, imgsz=e.imgsz, batch=e.batch, half=e.half
    )
    own = model_names(clf.model)
    if not set(own) <= set(labels):
        raise ModelError(
            f"classifier {role} predicts {sorted(set(own) - set(labels))} not in the taxonomy"
        )
    clf.labels = own  # the model's own order is the order of its probabilities
    return clf


def _onnx_detector(role: str, e: ModelEntry, path: Path, names: list[str], version: str) -> Any:
    from raasta.models.onnx_backend import OnnxDetector

    return OnnxDetector(
        role, path, names, version, default_conf=e.default_conf, imgsz=e.imgsz, nms_iou=e.nms_iou,
        max_det=e.max_det, batch=e.batch, half=e.half,
    )  # fmt: skip


#: ``(backend, task) -> factory``. Extend or patch (tests, RF-DETR later) by assigning here.
BACKENDS: dict[tuple[str, str], Factory] = {
    ("ultralytics", "detect"): _ultralytics_detector,
    ("ultralytics", "classify"): _ultralytics_classifier,
    ("onnx", "detect"): _onnx_detector,
}


def _check_classes(role: str, own: list[str], expected: list[str]) -> None:
    if own != expected:
        raise ModelError(f"detector {role} has classes {own}, the taxonomy expects {expected}")


def expected_classes(role: str, cfg: Config) -> list[str]:
    t = cfg.taxonomy
    return {
        "A": t.model_a.classes,
        "B": t.model_b.classes,
        "C": t.sign_types,
        "D": [*t.sign_condition, *[c for c in t.barrier_condition if c not in t.sign_condition]],
        "E": t.drainage_labels,
    }[role]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(role: str, cfg: Config, weights_dir: Path) -> tuple[ModelEntry, Path, str]:
    entry = cfg.models.registry[role]  # type: ignore[index]
    if not entry.weights:
        raise ModelError(
            f"model {role} has no weights set in configs/models.yaml (train or download them first)"
        )
    path = Path(entry.weights)
    path = path if path.is_absolute() else weights_dir / path
    if not path.exists():
        raise ModelError(f"model {role}: weights file {path} does not exist")
    digest = sha256_of(path)
    if entry.sha256 and entry.sha256 != digest:
        raise ModelError(
            f"model {role}: sha256 mismatch (config {entry.sha256[:12]}, file {digest[:12]})"
        )
    return entry, path, f"{role}-{digest[:8]}"


def _load(role: str, task: str, cfg: Config, weights_dir: Path) -> Any:
    entry, path, version = _resolve(role, cfg, weights_dir)
    if entry.task != task:
        raise ModelError(f"model {role} is a {entry.task} model, not {task}")
    factory = BACKENDS.get((entry.backend, entry.task))
    if factory is None:
        raise ModelError(
            f"backend {entry.backend!r} is not available for {entry.task} models (RF-DETR arrives with the bake-off)"
        )
    return factory(role, entry, path, expected_classes(role, cfg), version)


def load_detector(role: str, cfg: Config, weights_dir: Path) -> Detector:
    if role not in ("A", "B"):
        raise ModelError(f"{role!r} is not a detector role")
    det: Detector = _load(role, "detect", cfg, weights_dir)
    return det


def load_classifier(role: str, cfg: Config, weights_dir: Path) -> CropClassifier:
    if role not in ("C", "D", "E"):
        raise ModelError(f"{role!r} is not a classifier role")
    clf: CropClassifier = _load(role, "classify", cfg, weights_dir)
    return clf


def class_thresholds(role: str, cfg: Config) -> dict[str, float]:
    """Per-class score thresholds of a detector role (config ``class_conf`` over ``default_conf``)."""
    e = cfg.models.registry[role]  # type: ignore[index]
    return {c: e.class_conf.get(c, e.default_conf) for c in expected_classes(role, cfg)}


def blind_classes(cfg: Config, imagery: str) -> frozenset[str]:
    """Detector classes the models cannot see yet (never in their training data). None for the synthetic fixture,
    whose detections are made up with every class present."""
    if imagery == "fixture":
        return frozenset()
    return frozenset(c for role in ("A", "B") for c in cfg.models.registry[role].untrained_classes)  # type: ignore[index]


def sign_types_known(observations: Any) -> bool:
    """Whether this run's signs carry a type (Classifier C ran on them).

    Decided from the data, not from whether C has weights: results produced before C was registered have untyped
    signs, and treating them as typed would turn every typed requirement into a false "missing".
    """
    signs = observations[observations["class_name"] == "traffic_sign"]
    return bool(len(signs)) and bool(signs["sign_type"].notna().any())
