"""Model registry: roles A-E, the supplements and the vehicle mask from ``configs/models.yaml`` to loaded models.

Every detector is an RF-DETR ONNX export (``rfdetr_onnx.py``) and the sign-type classifier a DINOv2 ONNX export
(``dinov2_classifier.py``), all on ONNX Runtime. The native PyTorch weights (``weights``) are recorded for provenance
only. Loading checks, in this order: the ONNX path is set and exists, its sha256 matches, and the model's own classes
fit the taxonomy of its role, so a mismatched model fails loudly instead of mislabelling objects. Weights are never
in git (``data/weights/``). A backend is a function from ``(role, entry, path, classes_or_labels, version)`` to a
model; tests register their own.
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


def _rfdetr_detector(role: str, e: ModelEntry, path: Path, names: list[str], version: str) -> Any:
    from raasta.models.rfdetr_onnx import RfdetrModelError, RfdetrOnnxDetector

    try:
        det = RfdetrOnnxDetector(
            role, path, names, version, default_conf=e.default_conf, max_det=e.max_det
        )
    except RfdetrModelError as exc:
        raise ModelError(f"model {role}: {exc}") from exc
    if det.imgsz != e.imgsz:
        raise ModelError(
            f"model {role}: models.yaml says imgsz {e.imgsz}, the ONNX file was exported at {det.imgsz}"
        )
    return det


def _dinov2_classifier(
    role: str, e: ModelEntry, path: Path, labels: list[str], version: str
) -> Any:
    from raasta.models.dinov2_classifier import Dinov2ModelError, Dinov2OnnxClassifier

    try:
        clf = Dinov2OnnxClassifier(role, path, labels, version)
    except Dinov2ModelError as exc:
        raise ModelError(f"model {role}: {exc}") from exc
    if clf.imgsz != e.imgsz:
        raise ModelError(
            f"model {role}: models.yaml says imgsz {e.imgsz}, the ONNX file was exported at {clf.imgsz}"
        )
    return clf


#: ``(backend, task) -> factory``. Extend or patch (tests) by assigning here.
BACKENDS: dict[tuple[str, str], Factory] = {
    ("rfdetr", "detect"): _rfdetr_detector,
    ("dinov2", "classify"): _dinov2_classifier,
}


def detector_roles(cfg: Config) -> list[str]:
    """Models A and B plus every supplementary detector that has an ONNX export (ADR-017)."""
    return ["A", "B", *(n for n, s in cfg.models.supplements.items() if s.onnx_weights)]


def skippable_supplements(cfg: Config, imagery: str) -> frozenset[str]:
    """Supplementary detectors that need not run on this kind of imagery: every class they report is switched off
    for it (``SupplementEntry.off_classes``), so S03 drops all their boxes. Their effect on the parent model's own
    boxes is kept by S03 (``merge_supplements(skipped=...)``)."""
    return frozenset(
        n
        for n, s in cfg.models.supplements.items()
        if s.onnx_weights and set(s.classes) <= s.off_classes(imagery)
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


def _file(role: str, rel: str | None, sha: str | None, weights_dir: Path) -> tuple[Path, str]:
    if not rel:
        raise ModelError(
            f"model {role} has no onnx_weights set in configs/models.yaml (train or download them first)"
        )
    path = Path(rel)
    path = path if path.is_absolute() else weights_dir / path
    if not path.exists():
        raise ModelError(f"model {role}: ONNX weights file {path} does not exist")
    digest = sha256_of(path)
    if sha and sha != digest:
        raise ModelError(f"model {role}: sha256 mismatch (config {sha[:12]}, file {digest[:12]})")
    return path, digest


def model_version(role: str, cfg: Config) -> str:
    """``<role>-<first 8 hex digits of the ONNX file's sha256>``: what every result row and manifest records."""
    e = cfg.models.vehicle_mask if role == "V" else _entry(role, cfg)
    if e is None or not e.onnx_sha256:
        raise ModelError(f"model {role} has no onnx_sha256 in configs/models.yaml")
    return f"{role}-{e.onnx_sha256[:8]}"


def _load(role: str, task: str, cfg: Config, weights_dir: Path) -> Any:
    entry = _entry(role, cfg)
    if entry.task != task:
        raise ModelError(f"model {role} is a {entry.task} model, not {task}")
    factory = BACKENDS.get((entry.backend, entry.task))
    if factory is None:
        raise ModelError(f"backend {entry.backend!r} is not available for {entry.task} models")
    path, digest = _file(role, entry.onnx_weights, entry.onnx_sha256, weights_dir)
    return factory(role, entry, path, expected_classes(role, cfg), f"{role}-{digest[:8]}")


def load_detector(role: str, cfg: Config, weights_dir: Path) -> Detector:
    if role not in ("A", "B") and role not in cfg.models.supplements:
        raise ModelError(f"{role!r} is not a detector role")
    det: Detector = _load(role, "detect", cfg, weights_dir)
    return det


def load_classifier(role: str, cfg: Config, weights_dir: Path) -> CropClassifier:
    if role not in ("C", "D", "E"):
        raise ModelError(f"{role!r} is not a classifier role")
    clf: CropClassifier = _load(role, "classify", cfg, weights_dir)
    return clf


def load_vehicle_mask(cfg: Config, weights_dir: Path) -> Detector:
    """The COCO detector of the vehicle mask (RF-DETR with its released COCO weights); its classes are its own 80
    COCO names, of which ``vehicle_mask.classes`` count as vehicles."""
    from raasta.models.rfdetr_onnx import RfdetrModelError, RfdetrOnnxDetector, slot_classes

    vm: VehicleMask | None = cfg.models.vehicle_mask
    if vm is None:
        raise ModelError("models.vehicle_mask is not configured")
    path, digest = _file("vehicle_mask", vm.onnx_weights, vm.onnx_sha256, weights_dir)
    import onnxruntime as ort

    from raasta.models.onnx_backend import providers

    session = ort.InferenceSession(str(path), providers=providers())
    try:
        det = RfdetrOnnxDetector("V", path, slot_classes(session), f"V-{digest[:8]}", default_conf=vm.conf,
                                 max_det=300, session=session)  # fmt: skip
    except RfdetrModelError as exc:
        raise ModelError(f"vehicle mask: {exc}") from exc
    if det.imgsz != vm.imgsz:
        raise ModelError(
            f"vehicle mask: models.yaml says imgsz {vm.imgsz}, the ONNX file has {det.imgsz}"
        )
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
