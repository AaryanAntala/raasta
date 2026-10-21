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

from raasta.core.config import Config, ModelEntry, VehicleMask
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
    from raasta.models.onnx_backend import OnnxDetector, onnx_names

    det = OnnxDetector(
        role, path, names, version, default_conf=e.default_conf, imgsz=e.imgsz, nms_iou=e.nms_iou,
        max_det=e.max_det, batch=e.batch, half=e.half,
    )  # fmt: skip
    own = onnx_names(det.session)
    if own is not None:
        _check_classes(role, own, names)
    return det


def _onnx_classifier(role: str, e: ModelEntry, path: Path, labels: list[str], version: str) -> Any:
    from raasta.models.onnx_backend import OnnxClassifier, onnx_names

    clf = OnnxClassifier(role, path, labels, version, imgsz=e.imgsz)
    own = onnx_names(clf.session)
    if own is not None:
        if not set(own) <= set(labels):
            raise ModelError(
                f"classifier {role} predicts {sorted(set(own) - set(labels))} not in the taxonomy"
            )
        clf.labels = own
    return clf


#: ``(backend, task) -> factory``. Extend or patch (tests, RF-DETR later) by assigning here.
BACKENDS: dict[tuple[str, str], Factory] = {
    ("ultralytics", "detect"): _ultralytics_detector,
    ("ultralytics", "classify"): _ultralytics_classifier,
    ("onnx", "detect"): _onnx_detector,
    ("onnx", "classify"): _onnx_classifier,
}


def _check_classes(role: str, own: list[str], expected: list[str]) -> None:
    if own != expected:
        raise ModelError(f"detector {role} has classes {own}, the taxonomy expects {expected}")


def detector_roles(cfg: Config) -> list[str]:
    """Models A and B plus every supplementary detector that has weights (ADR-017)."""
    return ["A", "B", *(n for n, s in cfg.models.supplements.items() if s.weights)]


def skippable_supplements(cfg: Config, imagery: str) -> frozenset[str]:
    """Supplementary detectors that need not run on this kind of imagery: every class they report is switched off
    for it (``SupplementEntry.off_classes``), so S03 drops all their boxes. Their effect on the parent model's own
    boxes is kept by S03 (``merge_supplements(skipped=...)``)."""
    return frozenset(
        n
        for n, s in cfg.models.supplements.items()
        if s.weights and set(s.classes) <= s.off_classes(imagery)
    )


def _entry(role: str, cfg: Config) -> ModelEntry:
    if role in cfg.models.supplements:
        return cfg.models.supplements[role]
    return cfg.models.registry[role]  # type: ignore[index]


def parent_role(role: str, cfg: Config) -> str:
    """The model whose classes a detector reports: itself for A and B, the parent for a supplement."""
    sup = cfg.models.supplements.get(role)
    return sup.adds_to if sup is not None else role


def expected_classes(role: str, cfg: Config) -> list[str]:
    if role in cfg.models.supplements:
        s = cfg.models.supplements[role]
        return list(s.model_classes or s.classes)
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


def _file(
    role: str, rel: str | None, sha: str | None, weights_dir: Path, what: str
) -> tuple[Path, str]:
    if not rel:
        raise ModelError(
            f"model {role} has no {what} set in configs/models.yaml (train or download them first)"
        )
    path = Path(rel)
    path = path if path.is_absolute() else weights_dir / path
    if not path.exists():
        raise ModelError(f"model {role}: {what} file {path} does not exist")
    digest = sha256_of(path)
    if sha and sha != digest:
        raise ModelError(f"model {role}: sha256 mismatch (config {sha[:12]}, file {digest[:12]})")
    return path, digest


def _resolve(
    role: str, cfg: Config, weights_dir: Path, onnx: bool = False
) -> tuple[ModelEntry, Path, str]:
    """The entry, its weights file and the version string. ``onnx``: the ONNX export instead of the native
    weights; its version carries the native weights' hash too, so a result names the model it came from."""
    entry = _entry(role, cfg)
    if onnx:
        path, digest = _file(
            role, entry.onnx_weights, entry.onnx_sha256, weights_dir, "ONNX weights"
        )
        native = (entry.sha256 or "unknown")[:8]
        return entry, path, f"{role}-{native}-onnx{digest[:8]}"
    path, digest = _file(role, entry.weights, entry.sha256, weights_dir, "weights")
    return entry, path, f"{role}-{digest[:8]}"


def _load(role: str, task: str, cfg: Config, weights_dir: Path, onnx: bool = False) -> Any:
    entry, path, version = _resolve(role, cfg, weights_dir, onnx)
    if entry.task != task:
        raise ModelError(f"model {role} is a {entry.task} model, not {task}")
    factory = BACKENDS.get(("onnx" if onnx else entry.backend, entry.task))
    if factory is None:
        raise ModelError(
            f"backend {entry.backend!r} is not available for {entry.task} models (RF-DETR arrives with the bake-off)"
        )
    return factory(role, entry, path, expected_classes(role, cfg), version)


def load_detector(role: str, cfg: Config, weights_dir: Path, onnx: bool = False) -> Detector:
    if role not in ("A", "B") and role not in cfg.models.supplements:
        raise ModelError(f"{role!r} is not a detector role")
    det: Detector = _load(role, "detect", cfg, weights_dir, onnx)
    return det


def load_classifier(
    role: str, cfg: Config, weights_dir: Path, onnx: bool = False
) -> CropClassifier:
    if role not in ("C", "D", "E"):
        raise ModelError(f"{role!r} is not a classifier role")
    clf: CropClassifier = _load(role, "classify", cfg, weights_dir, onnx)
    return clf


def load_vehicle_mask(cfg: Config, weights_dir: Path, onnx: bool = False) -> Detector:
    """The COCO detector of the vehicle mask; its classes are the model's own (80 COCO names)."""
    vm: VehicleMask | None = cfg.models.vehicle_mask
    if vm is None:
        raise ModelError("models.vehicle_mask is not configured")
    rel, sha = (vm.onnx_weights, vm.onnx_sha256) if onnx else (vm.weights, vm.sha256)
    path, digest = _file(
        "vehicle_mask", rel, sha, weights_dir, "ONNX weights" if onnx else "weights"
    )
    version = f"V-{digest[:8]}"
    if onnx:
        import onnxruntime as ort

        from raasta.models.onnx_backend import OnnxDetector, onnx_names

        from raasta.models.onnx_backend import providers

        session = ort.InferenceSession(str(path), providers=providers())
        names = onnx_names(session)
        if names is None:
            raise ModelError("the vehicle-mask ONNX file carries no class names")
        det: Detector = OnnxDetector("V", path, names, version, default_conf=vm.conf, imgsz=vm.imgsz,
                                     nms_iou=0.7, max_det=300, batch=1, session=session)  # fmt: skip
    else:
        from raasta.models.ultralytics_backend import UltralyticsDetector, model_names
        from raasta.models.ultralytics_backend import _load as _yolo

        model = _yolo(path)
        det = UltralyticsDetector("V", path, model_names(model), version, default_conf=vm.conf, imgsz=vm.imgsz,
                                  nms_iou=0.7, max_det=300, batch=16, model=model)  # fmt: skip
    missing = set(vm.classes) - set(det.classes)
    if missing:
        raise ModelError(f"the vehicle-mask model has no classes {sorted(missing)}")
    return det


def class_thresholds(role: str, cfg: Config) -> dict[str, float]:
    """Per-class score thresholds of a detector role (config ``class_conf`` over ``default_conf``)."""
    e = _entry(role, cfg)
    return {c: e.class_conf.get(c, e.default_conf) for c in expected_classes(role, cfg)}


def blind_classes(cfg: Config, imagery: str, lighting: str = "day") -> frozenset[str]:
    """Detector classes the models cannot see yet (never in their training data). None for the synthetic fixture,
    whose detections are made up with every class present. A class a supplementary detector with weights covers
    is not blind (ADR-017)."""
    if imagery == "fixture":
        return frozenset()
    if (
        lighting == "night"
    ):  # headlights show lit signs, not cracks, barriers or faded lines: only signs are assessed
        return frozenset(cfg.taxonomy.model_a.classes) | (
            set(cfg.taxonomy.model_b.classes) - {"traffic_sign"}
        )
    untrained = {c for role in ("A", "B") for c in cfg.models.registry[role].untrained_classes}
    covered = {
        c
        for n in detector_roles(cfg)[2:]
        for c in cfg.models.supplements[n].classes
        if c not in cfg.models.supplements[n].off_classes(imagery)
    }
    return frozenset(untrained - covered)


def sign_types_known(observations: Any) -> bool:
    """Whether this run's signs carry a type (Classifier C ran on them).

    Decided from the data, not from whether C has weights: results produced before C was registered have untyped
    signs, and treating them as typed would turn every typed requirement into a false "missing".
    """
    signs = observations[observations["class_name"] == "traffic_sign"]
    return bool(len(signs)) and bool(signs["sign_type"].notna().any())
