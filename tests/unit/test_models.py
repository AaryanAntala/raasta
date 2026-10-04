"""Model registry, Ultralytics and ONNX backends (task C3). No weights are needed: fakes and a tiny ONNX graph."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from raasta.core.config import Config, default_config_dir, load_config
from raasta.models import onnx_backend, registry, ultralytics_backend
from raasta.models.base import Detection, thresholds
from raasta.models.onnx_backend import OnnxDetector, decode, letterbox, nms
from raasta.models.registry import (
    ModelError,
    class_thresholds,
    expected_classes,
    load_classifier,
    load_detector,
)
from raasta.models.ultralytics_backend import UltralyticsClassifier, UltralyticsDetector


@pytest.fixture(scope="module")
def base_cfg() -> Config:
    return load_config(default_config_dir())


def cfg_with(base: Config, role: str, **update: Any) -> Config:
    entry = base.models.registry[role].model_copy(update={"sha256": None, **update})  # type: ignore[index]
    models = base.models.model_copy(update={"registry": {**base.models.registry, role: entry}})
    return base.model_copy(update={"models": models})


def weights(tmp_path: Path, content: bytes = b"weights") -> tuple[str, str]:
    (tmp_path / "w.pt").write_bytes(content)
    return "w.pt", hashlib.sha256(content).hexdigest()


# ------------------------------------------------------------------ fakes
class FakeBoxes:
    def __init__(self, rows: list[tuple[float, float, float, float, float, int]]) -> None:
        a = np.array(rows, dtype=float).reshape(-1, 6)
        self.xyxy, self.conf, self.cls = a[:, :4], a[:, 4], a[:, 5]


class FakeYolo:
    """Stands in for ``ultralytics.YOLO``: returns the same boxes for every image and records the call."""

    def __init__(
        self, names: Any, rows: list[tuple[float, float, float, float, float, int]] | None = None
    ) -> None:
        self.names, self.rows, self.calls = names, rows or [], []

    def predict(self, source: list[Any], **kw: Any) -> list[SimpleNamespace]:
        self.calls.append({"n": len(source), **kw})
        kept = [
            r for r in self.rows if r[4] >= kw.get("conf", 0.0)
        ]  # the library applies its own floor
        return [SimpleNamespace(boxes=FakeBoxes(kept)) for _ in source]


CLASSES = ["pothole", "alligator_crack"]


# ------------------------------------------------------------------ base helpers
def test_thresholds_fall_back_to_default() -> None:
    assert thresholds(CLASSES, {"pothole": 0.6}, 0.25) == {"pothole": 0.6, "alligator_crack": 0.25}


# ------------------------------------------------------------------ ultralytics detector
def test_per_class_thresholds_run_at_the_floor_and_filter_per_class() -> None:
    rows = [
        (0, 0, 10, 10, 0.30, 0),
        (0, 0, 20, 20, 0.30, 1),
        (5, 5, 9, 9, 0.80, 1),
        (1, 1, 2, 2, 0.10, 0),
    ]
    fake = FakeYolo(CLASSES, rows)
    det = UltralyticsDetector(
        "A",
        Path("x"),
        CLASSES,
        "A-1",
        default_conf=0.25,
        imgsz=960,
        nms_iou=0.7,
        max_det=300,
        batch=2,
        half=True,
        model=fake,
    )
    out = det.predict(
        [Path("a/img1.jpg"), Path("a/img2.jpg"), Path("a/img3.jpg")],
        {"pothole": 0.2, "alligator_crack": 0.5},
    )
    assert [c["n"] for c in fake.calls] == [2, 1]  # batches of 2
    assert (
        fake.calls[0]["conf"] == pytest.approx(0.2)
        and fake.calls[0]["iou"] == 0.7
        and fake.calls[0]["imgsz"] == 960
    )
    assert (
        fake.calls[0]["agnostic_nms"] is False
        and fake.calls[0]["augment"] is False
        and fake.calls[0]["half"] is False
    )  # no GPU here
    first = out[0]
    assert [(d.class_name, d.score) for d in first] == [
        ("pothole", 0.3),
        ("alligator_crack", 0.8),
    ]  # 0.30 < 0.5 dropped for the crack, 0.10 < 0.2 for the hole
    assert first[0] == Detection("img1", "A", 0, "pothole", 0.3, (0.0, 0.0, 10.0, 10.0))
    assert [d.image_id for d in out[2]] == ["img3", "img3"]


def test_detector_with_no_hits_returns_empty_lists() -> None:
    det = UltralyticsDetector(
        "A",
        Path("x"),
        CLASSES,
        "A-1",
        default_conf=0.25,
        imgsz=640,
        nms_iou=0.7,
        max_det=10,
        batch=4,
        model=FakeYolo(CLASSES),
    )
    assert det.predict([Path("a.jpg"), Path("b.jpg")], {}) == [[], []]
    assert det.predict([], {}) == []


def test_classifier_returns_label_and_score_per_crop() -> None:
    class Probs:
        def __init__(self, top: int, conf: float) -> None:
            self.top1, self.top1conf = top, conf

    class Clf:
        def __init__(self) -> None:
            self.names = {0: "drain_clear", 1: "drain_blocked"}

        def predict(self, crops: list[Any], **kw: Any) -> list[SimpleNamespace]:
            return [SimpleNamespace(probs=Probs(int(c.mean() > 100), 0.9)) for c in crops]

    clf = UltralyticsClassifier(
        "E", Path("x"), ["drain_clear", "drain_blocked"], "E-1", batch=2, model=Clf()
    )
    dark, bright = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 200, np.uint8)
    assert clf.predict([dark, bright, dark]) == [
        ("drain_clear", 0.9),
        ("drain_blocked", 0.9),
        ("drain_clear", 0.9),
    ]


def test_model_names_accepts_dict_or_list() -> None:
    assert ultralytics_backend.model_names(SimpleNamespace(names={1: "b", 0: "a"})) == ["a", "b"]
    assert ultralytics_backend.model_names(SimpleNamespace(names=["a", "b"])) == ["a", "b"]


# ------------------------------------------------------------------ registry
def test_missing_weights_and_bad_hash_and_wrong_role(base_cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="no weights set"):
        load_classifier("D", base_cfg, tmp_path)  # D has no weights yet
    path, _ = weights(tmp_path)
    with pytest.raises(ModelError, match="does not exist"):
        load_detector("A", cfg_with(base_cfg, "A", weights="nope.pt"), tmp_path)
    with pytest.raises(ModelError, match="sha256 mismatch"):
        load_detector("A", cfg_with(base_cfg, "A", weights=path, sha256="0" * 64), tmp_path)
    with pytest.raises(ModelError, match="not a detector role"):
        load_detector("C", base_cfg, tmp_path)
    with pytest.raises(ModelError, match="not a classifier role"):
        load_classifier("A", base_cfg, tmp_path)
    with pytest.raises(ModelError, match="not classify"):
        load_classifier("C", cfg_with(base_cfg, "C", weights=path, task="detect"), tmp_path)
    with pytest.raises(ModelError, match="RF-DETR"):
        load_detector("A", cfg_with(base_cfg, "A", weights=path, backend="rfdetr"), tmp_path)


def test_registry_loads_through_a_registered_backend_and_versions_by_hash(
    base_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest = weights(tmp_path)
    seen: dict[str, Any] = {}

    def factory(role: str, entry: Any, p: Path, names: list[str], version: str) -> Any:
        seen.update(role=role, path=p, names=names, version=version, tier=entry.licence_tier)
        return SimpleNamespace(name=role, version=version, classes=names)

    monkeypatch.setitem(registry.BACKENDS, ("onnx", "detect"), factory)
    det = load_detector(
        "A", cfg_with(base_cfg, "A", weights=path, sha256=digest, backend="onnx"), tmp_path
    )
    assert det.version == f"A-{digest[:8]}" and seen["path"] == tmp_path / path
    assert seen["names"] == base_cfg.taxonomy.model_a.classes and seen["tier"] == "poc"


def test_detector_with_wrong_classes_is_refused(
    base_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = weights(tmp_path)
    monkeypatch.setattr(ultralytics_backend, "_load", lambda p: FakeYolo(["wrong", "order"]))
    with pytest.raises(ModelError, match="taxonomy expects"):
        load_detector("A", cfg_with(base_cfg, "A", weights=path), tmp_path)
    good = FakeYolo(base_cfg.taxonomy.model_a.classes)
    monkeypatch.setattr(ultralytics_backend, "_load", lambda p: good)
    assert (
        load_detector("A", cfg_with(base_cfg, "A", weights=path), tmp_path).classes
        == base_cfg.taxonomy.model_a.classes
    )


def test_classifier_labels_must_be_in_the_taxonomy(
    base_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = weights(tmp_path)
    monkeypatch.setattr(
        ultralytics_backend, "_load", lambda p: FakeYolo({0: "drain_clear", 1: "made_up"})
    )
    with pytest.raises(ModelError, match="not in the taxonomy"):
        load_classifier("E", cfg_with(base_cfg, "E", weights=path), tmp_path)
    monkeypatch.setattr(
        ultralytics_backend, "_load", lambda p: FakeYolo({0: "drain_blocked", 1: "drain_clear"})
    )
    assert load_classifier("E", cfg_with(base_cfg, "E", weights=path), tmp_path).labels == [
        "drain_blocked",
        "drain_clear",
    ]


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


# ------------------------------------------------------------------ onnx: pre- and post-processing
def test_letterbox_keeps_aspect_and_reports_the_offset() -> None:
    img = np.full(
        (100, 200, 3), 50, np.uint8
    )  # wide image into a 100 square: scale 0.5, bars top and bottom
    out, scale, (px, py) = letterbox(img, 100)
    assert out.shape == (100, 100, 100 // 100 * 3) and scale == 0.5 and (px, py) == (0.0, 25.0)
    assert out[0, 0, 0] == onnx_backend.PAD_VALUE and out[50, 50, 0] == 50


def raw_output(
    rows: list[tuple[float, float, float, float, list[float]]], n_classes: int = 2
) -> np.ndarray:
    """A ``(1, 4 + nc, n)`` model output from ``(cx, cy, w, h, class scores)`` rows."""
    a = np.array([[cx, cy, w, h, *s] for cx, cy, w, h, s in rows], dtype=np.float32)
    return a.T[None]


def test_decode_maps_boxes_back_applies_thresholds_and_suppresses_duplicates() -> None:
    # original image 100 x 200, letterboxed at scale 0.5 with y-pad 25: a box at (60..100, 50..70) in the square
    # is (120..200, 50..90) in the original (y: (50-25)/0.5 .. (70-25)/0.5)
    raw = raw_output(
        [
            (80, 60, 40, 20, [0.9, 0.0]),  # kept
            (81, 60, 40, 20, [0.8, 0.0]),  # duplicate of the first, suppressed
            (30, 60, 10, 10, [0.0, 0.4]),  # class 1 below its own threshold of 0.5
            (30, 40, 10, 10, [0.3, 0.0]),  # class 0 below 0.5 default? thresholds below
        ]
    )
    thr = {"pothole": 0.5, "alligator_crack": 0.5}
    hits = decode(raw, CLASSES, thr, 0.7, 300, 0.5, (0.0, 25.0), (100, 200))
    assert len(hits) == 1
    cls, score, box = hits[0]
    assert (
        cls == 0
        and score == pytest.approx(0.9)
        and box == pytest.approx((120.0, 50.0, 200.0, 90.0))
    )
    assert (
        len(
            decode(
                raw,
                CLASSES,
                {"pothole": 0.5, "alligator_crack": 0.3},
                0.7,
                300,
                0.5,
                (0.0, 25.0),
                (100, 200),
            )
        )
        == 2
    )
    assert (
        decode(
            raw,
            CLASSES,
            {"pothole": 0.99, "alligator_crack": 0.99},
            0.7,
            300,
            0.5,
            (0.0, 25.0),
            (100, 200),
        )
        == []
    )


def test_boxes_are_clipped_to_the_image_and_max_det_applies() -> None:
    raw = raw_output(
        [(5, 5, 40, 40, [0.9, 0.0]), (150, 150, 10, 10, [0.8, 0.0]), (180, 20, 10, 10, [0.7, 0.0])]
    )
    hits = decode(
        raw, CLASSES, {"pothole": 0.1, "alligator_crack": 0.1}, 0.7, 2, 1.0, (0.0, 0.0), (100, 200)
    )
    assert len(hits) == 2 and hits[0][2] == (0.0, 0.0, 25.0, 25.0)  # clipped at 0
    assert [h[1] for h in hits] == sorted([h[1] for h in hits], reverse=True)


def test_nms_is_class_aware_and_deterministic() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], dtype=float)
    scores = np.array([0.9, 0.9, 0.9])
    assert nms(boxes, scores, np.array([0, 0, 1]), 0.5) == [
        0,
        2,
    ]  # the tie goes to the lower index; other class kept
    assert nms(boxes, scores, np.array([0, 0, 1]), 0.5) == nms(
        boxes, scores, np.array([0, 0, 1]), 0.5
    )


# ------------------------------------------------------------------ onnx: a real session on a tiny model
def tiny_onnx(path: Path, raw: np.ndarray) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(raw.shape))
    const = numpy_helper.from_array(raw.astype(np.float32), "const")
    graph = helper.make_graph(
        [helper.make_node("Identity", ["const"], ["output0"])], "tiny", [x], [y], [const]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_onnx_detector_runs_a_real_session(tmp_path: Path) -> None:
    import cv2

    img = np.full(
        (32, 64, 3), 120, np.uint8
    )  # 64 x 32 image, letterboxed to 64: scale 1.0, y-pad 16
    cv2.imwrite(str(tmp_path / "frame_007.jpg"), img)
    raw = raw_output([(32, 32, 20, 10, [0.0, 0.9])])  # centre of the picture, class 1
    tiny_onnx(tmp_path / "m.onnx", raw)
    det = OnnxDetector(
        "A",
        tmp_path / "m.onnx",
        CLASSES,
        "A-test",
        default_conf=0.25,
        imgsz=64,
        nms_iou=0.7,
        max_det=10,
        batch=4,
    )
    (hits,) = det.predict([tmp_path / "frame_007.jpg"], {})
    assert (
        len(hits) == 1
        and hits[0].class_name == "alligator_crack"
        and hits[0].image_id == "frame_007"
    )
    assert hits[0].box_xyxy == pytest.approx(
        (22.0, 11.0, 42.0, 21.0), abs=1e-3
    )  # (32+-10, 32+-5) minus the y-pad of 16
    with pytest.raises(OSError, match="cannot read"):
        det.predict([tmp_path / "missing.jpg"], {})
    assert det.predict([], {}) == []
