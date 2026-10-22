"""Decoding of the retired YOLOv8 ONNX exports (``training/incumbent.py``), used only to benchmark them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from raasta.training import incumbent
from raasta.training.incumbent import YoloOnnxDetector, decode, letterbox

CLASSES = ["pothole", "alligator_crack"]


# ------------------------------------------------------------------ onnx: pre- and post-processing
def test_letterbox_keeps_aspect_and_reports_the_offset() -> None:
    img = np.full(
        (100, 200, 3), 50, np.uint8
    )  # wide image into a 100 square: scale 0.5, bars top and bottom
    out, scale, (px, py) = letterbox(img, 100)
    assert out.shape == (100, 100, 100 // 100 * 3) and scale == 0.5 and (px, py) == (0.0, 25.0)
    assert out[0, 0, 0] == incumbent.PAD_VALUE and out[50, 50, 0] == 50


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
    det = YoloOnnxDetector(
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
