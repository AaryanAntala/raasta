"""RF-DETR ONNX backend (commercial rebuild plan): pre-processing, decoding, metadata and the registry entry.

No trained weights are needed: a tiny ONNX graph returns fixed ``dets``/``labels`` tensors. Where the ``rfdetr``
package is installed, pre-processing and decoding are also compared with RF-DETR's own implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from raasta.core.config import Config, default_config_dir, load_config
from raasta.models.registry import ModelError, load_detector
from raasta.models.rfdetr_onnx import (
    RfdetrMeta,
    RfdetrModelError,
    RfdetrOnnxDetector,
    decode,
    preprocess,
    select_topk,
)

pytest.importorskip("cv2")

CLASSES = ["pothole", "alligator_crack", "longitudinal_crack"]
SLOTS: list[str | None] = [*CLASSES, None]


def test_preprocess_is_pillow_bilinear_then_imagenet_normalisation() -> None:
    from PIL import Image

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)  # odd sizes catch off-by-half errors
    x = preprocess(img, 32)
    assert x.shape == (1, 3, 32, 32) and x.dtype == np.float32
    small = np.asarray(
        Image.fromarray(img[:, :, ::-1].copy()).resize((32, 32), Image.Resampling.BILINEAR)
    )
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    ref = ((small / 255.0 - mean) / std).transpose(2, 0, 1)
    np.testing.assert_allclose(x[0], ref, atol=1e-5)


def test_preprocess_upscales_too_and_rejects_other_inputs() -> None:
    img = np.zeros((8, 8, 3), np.uint8)
    assert preprocess(img, 16).shape == (1, 3, 16, 16)
    with pytest.raises(ValueError):
        preprocess(np.zeros((8, 8), np.uint8), 16)
    with pytest.raises(ValueError):
        preprocess(np.zeros((8, 8, 3), np.float32), 16)


def test_preprocess_matches_rfdetr_training_and_validation_transform() -> None:
    coco = pytest.importorskip("rfdetr.datasets.coco")
    from PIL import Image

    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)  # RGB
    ref, _ = coco.make_coco_transforms_square_div_64("val", 64)(Image.fromarray(img), None)
    np.testing.assert_allclose(preprocess(img[:, :, ::-1].copy(), 64)[0], ref.numpy(), atol=1e-5)


def test_topk_ranks_query_class_pairs_together_with_index_tiebreak() -> None:
    scores = np.array([[0.9, 0.8], [0.8, 0.1], [0.95, 0.0]], dtype=np.float32)
    s, q, k = select_topk(scores, 4)
    assert s.tolist() == pytest.approx([0.95, 0.9, 0.8, 0.8])
    assert list(zip(q.tolist(), k.tolist(), strict=True)) == [
        (2, 0),
        (0, 0),
        (0, 1),
        (1, 0),
    ]  # query 0 gives 2
    assert select_topk(scores, 0)[0].size == 0


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def test_decode_drops_background_applies_class_thresholds_and_scales_boxes() -> None:
    boxes = np.array(
        [[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.4, 0.4], [0.9, 0.5, 0.1, 0.1]], dtype=np.float32
    )
    logits = np.full((3, 4), -9.0, dtype=np.float32)
    logits[0, 0] = logit(0.6)  # pothole 0.6
    logits[1, 1] = logit(0.3)  # crack 0.3, under its 0.5 threshold
    logits[2, 3] = logit(0.99)  # background slot: never reported
    out = decode(
        boxes,
        logits,
        SLOTS,
        {"pothole": 0.5, "alligator_crack": 0.5, "longitudinal_crack": 0.5},
        300,
        200,
        100,
    )
    assert len(out) == 1
    name, score, box = out[0]
    assert name == "pothole" and score == pytest.approx(0.6, abs=1e-6)
    assert box == pytest.approx((80.0, 30.0, 120.0, 70.0))
    lower = decode(
        boxes,
        logits,
        SLOTS,
        {"pothole": 0.5, "alligator_crack": 0.2, "longitudinal_crack": 0.5},
        300,
        200,
        100,
    )
    assert [n for n, _, _ in lower] == ["pothole", "alligator_crack"]
    assert lower[1][2][0] == 0.0  # clipped at the left edge


def test_decode_caps_candidates_before_thresholding() -> None:
    boxes = np.tile([[0.5, 0.5, 0.1, 0.1]], (5, 1)).astype(np.float32)
    logits = np.full((5, 4), -9.0, dtype=np.float32)
    logits[:, 0] = [logit(p) for p in (0.9, 0.8, 0.7, 0.6, 0.5)]
    thr = dict.fromkeys(CLASSES, 0.1)
    assert len(decode(boxes, logits, SLOTS, thr, 3, 10, 10)) == 3


def test_decode_refuses_mismatched_shapes() -> None:
    thr = dict.fromkeys(CLASSES, 0.1)
    with pytest.raises(RfdetrModelError):
        decode(np.zeros((2, 4), np.float32), np.zeros((2, 3), np.float32), SLOTS, thr, 10, 1, 1)
    with pytest.raises(RfdetrModelError):
        decode(np.zeros((3, 4), np.float32), np.zeros((2, 4), np.float32), SLOTS, thr, 10, 1, 1)


def test_decode_matches_rfdetr_decode_detections() -> None:
    rf = pytest.importorskip("rfdetr.export._runtime.decode")
    rng = np.random.default_rng(2)
    boxes = rng.uniform(0.05, 0.95, (300, 4)).astype(np.float32)
    logits = rng.normal(-4, 2.5, (300, 4)).astype(np.float32)
    ref = rf.decode_detections(
        boxes, logits, (640, 480), threshold=0.2, num_select=300, background_class_id=-1
    )
    ours = decode(
        boxes, logits, SLOTS, dict.fromkeys(CLASSES, 0.2 + 1e-7), 300, 640, 480
    )  # theirs is a strict >
    assert [CLASSES.index(n) for n, _, _ in ours] == ref.class_id.tolist()
    np.testing.assert_allclose([s for _, s, _ in ours], ref.confidence, rtol=1e-6)
    np.testing.assert_allclose(np.array([b for _, _, b in ours]), ref.xyxy, rtol=1e-5, atol=1e-3)


def test_meta_round_trip_and_missing_metadata() -> None:
    meta = RfdetrMeta(SLOTS, 640, 300)
    assert RfdetrMeta.from_props(meta.to_props()) == meta
    with pytest.raises(RfdetrModelError, match="no RF-DETR metadata"):
        RfdetrMeta.from_props({"names": "{0: 'a'}"})
    with pytest.raises(RfdetrModelError):
        RfdetrMeta.from_props({**meta.to_props(), "raasta_slot_names": "[1, 2]"})


def tiny_rfdetr(
    path: Path, boxes: np.ndarray, logits: np.ndarray, meta: RfdetrMeta | None, size: int = 64
) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, size, size])
    outs = [
        helper.make_tensor_value_info("dets", TensorProto.FLOAT, [1, *boxes.shape]),
        helper.make_tensor_value_info("labels", TensorProto.FLOAT, [1, *logits.shape]),
    ]
    consts = [numpy_helper.from_array(boxes[None].astype(np.float32), "b"),
              numpy_helper.from_array(logits[None].astype(np.float32), "l")]  # fmt: skip
    nodes = [
        helper.make_node("Identity", ["b"], ["dets"]),
        helper.make_node("Identity", ["l"], ["labels"]),
    ]
    model = helper.make_model(helper.make_graph(nodes, "tiny", [x], outs, consts),
                              opset_imports=[helper.make_opsetid("", 13)])  # fmt: skip
    model.ir_version = 8
    for k, v in (meta.to_props() if meta else {}).items():
        p = model.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(model, str(path))


@pytest.fixture
def frame(tmp_path: Path) -> Path:
    import cv2

    p = tmp_path / "frame_003.jpg"
    cv2.imwrite(str(p), np.full((50, 100, 3), 90, np.uint8))
    return p


def two_hits() -> tuple[np.ndarray, np.ndarray]:
    boxes = np.array([[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.1, 0.1]], dtype=np.float32)
    logits = np.full((2, 4), -9.0, dtype=np.float32)
    logits[0, 1], logits[1, 0] = logit(0.8), logit(0.3)
    return boxes, logits


def test_detector_runs_a_real_session_with_per_class_thresholds(
    tmp_path: Path, frame: Path
) -> None:
    pytest.importorskip("onnxruntime")
    tiny_rfdetr(tmp_path / "m.onnx", *two_hits(), RfdetrMeta(SLOTS, 64, 300))
    det = RfdetrOnnxDetector(
        "A", tmp_path / "m.onnx", [*CLASSES, "patch"], "A-x", default_conf=0.25, max_det=300
    )
    (hits,) = det.predict([frame], {})
    assert [(d.class_name, d.class_id, d.image_id) for d in hits] == [("alligator_crack", 1, "frame_003"),
                                                                       ("pothole", 0, "frame_003")]  # fmt: skip
    assert hits[0].box_xyxy == pytest.approx((40.0, 20.0, 60.0, 30.0))
    (strict,) = det.predict([frame], {"pothole": 0.5})
    assert [d.class_name for d in strict] == ["alligator_crack"]
    assert det.imgsz == 64
    det.imgsz = 64  # the same size is fine
    with pytest.raises(RfdetrModelError, match="cannot run at 128"):
        det.imgsz = 128


def test_detector_refuses_files_it_cannot_trust(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    boxes, logits = two_hits()
    tiny_rfdetr(tmp_path / "plain.onnx", boxes, logits, None)
    with pytest.raises(RfdetrModelError, match="no RF-DETR metadata"):
        RfdetrOnnxDetector(
            "A", tmp_path / "plain.onnx", CLASSES, "v", default_conf=0.25, max_det=300
        )
    tiny_rfdetr(
        tmp_path / "other.onnx", boxes, logits, RfdetrMeta(["sign", None, None, None], 64, 300)
    )
    with pytest.raises(RfdetrModelError, match="not in"):
        RfdetrOnnxDetector(
            "A", tmp_path / "other.onnx", CLASSES, "v", default_conf=0.25, max_det=300
        )
    tiny_rfdetr(tmp_path / "size.onnx", boxes, logits, RfdetrMeta(SLOTS, 32, 300))
    with pytest.raises(RfdetrModelError, match="resolution"):
        RfdetrOnnxDetector(
            "A", tmp_path / "size.onnx", CLASSES, "v", default_conf=0.25, max_det=300
        )


@pytest.fixture(scope="module")
def base_cfg() -> Config:
    return load_config(default_config_dir())


def rfdetr_cfg(base: Config, onnx_rel: str, imgsz: int, sha: str | None = None) -> Config:
    entry = base.models.registry["A"].model_copy(
        update={"backend": "rfdetr", "onnx_weights": onnx_rel, "onnx_sha256": sha, "imgsz": imgsz}
    )
    models = base.models.model_copy(update={"registry": {**base.models.registry, "A": entry}})
    return base.model_copy(update={"models": models})


def test_registry_serves_rfdetr_from_onnx_and_checks_the_size(
    base_cfg: Config, tmp_path: Path
) -> None:
    pytest.importorskip("onnxruntime")
    classes = base_cfg.taxonomy.model_a.classes
    boxes, logits = np.zeros((2, 4), np.float32), np.full((2, len(classes) + 1), -9.0, np.float32)
    tiny_rfdetr(tmp_path / "a.onnx", boxes, logits, RfdetrMeta([*classes, None], 64, 300))
    from raasta.models.registry import sha256_of

    digest = sha256_of(tmp_path / "a.onnx")
    det: Any = load_detector("A", rfdetr_cfg(base_cfg, "a.onnx", 64, digest), tmp_path)
    assert isinstance(det, RfdetrOnnxDetector) and det.version == f"A-{digest[:8]}"
    with pytest.raises(ModelError, match="sha256 mismatch"):
        load_detector("A", rfdetr_cfg(base_cfg, "a.onnx", 64, "0" * 64), tmp_path)
    with pytest.raises(ModelError, match="exported at 64"):
        load_detector("A", rfdetr_cfg(base_cfg, "a.onnx", 640), tmp_path)


def test_parity_pairs_detections_as_sets_and_tolerates_only_weak_differences() -> None:
    from raasta.training.train_rfdetr import ParityError, compare_detections

    a = ("pothole", 0.90, (10.0, 10.0, 50.0, 50.0))
    b = ("alligator_crack", 0.40, (0.0, 0.0, 100.0, 100.0))
    weak = ("pothole", 0.07, (60.0, 60.0, 70.0, 70.0))  # below the strict score: may go unpaired
    shifted = (
        "pothole",
        0.065,
        (61.0, 61.0, 72.0, 70.0),
    )  # the same weak box, moved by a swapped query
    n, iou, gap, unpaired = compare_detections(
        [a, b, weak], [b, ("pothole", 0.901, (10.0, 10.0, 50.0, 50.1)), shifted]
    )
    assert n == 2 and iou > 0.99 and gap == pytest.approx(0.001) and unpaired == 2
    assert (
        compare_detections([weak], [("pothole", 0.09, weak[2])])[3] == 2
    )  # weak pair, scores apart
    with pytest.raises(ParityError, match="no partner"):
        compare_detections([a, b], [b])
    with pytest.raises(
        ParityError, match="no partner"
    ):  # a strict-band detection only one runtime has
        compare_detections([], [("pothole", 0.35, weak[2])])
    with pytest.raises(ParityError, match="scores"):
        compare_detections([a], [("pothole", 0.80, a[2])])
    with pytest.raises(
        ParityError, match="scores"
    ):  # 0.28 against 0.31: one side is in the strict band
        compare_detections([("pothole", 0.28, weak[2])], [("pothole", 0.31, weak[2])])
    with pytest.raises(ParityError, match="no partner"):  # same box, other class
        compare_detections([a], [("patch", 0.90, a[2])])


def test_coco_slot_layout_follows_category_ids() -> None:
    pytest.importorskip("rfdetr")
    from raasta.training.train_rfdetr import coco_slot_names

    slots = coco_slot_names(91)
    assert len(slots) == 91 and slots[0] is None and slots[1] == "person" and slots[3] == "car"
    assert slots[12] is None and slots[90] == "toothbrush"  # COCO skips id 12
    assert len([s for s in slots if s is not None]) == 80
    with pytest.raises(ValueError, match="cannot hold"):
        coco_slot_names(90)


def test_slot_classes_are_the_named_slots_in_order() -> None:
    from raasta.models.rfdetr_onnx import slot_classes

    class Session:
        def __init__(self, slots: list[str | None]) -> None:
            self.props = RfdetrMeta(slots, 64, 300).to_props()

        def get_modelmeta(self) -> Any:
            return type("M", (), {"custom_metadata_map": self.props})()

    assert slot_classes(Session([None, "person", None, "car"])) == ["person", "car"]
    with pytest.raises(RfdetrModelError, match="twice"):
        slot_classes(Session(["car", "car", None]))
