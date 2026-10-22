"""Library-independent detector evaluation, CPU timing and the contest verdict (commercial rebuild plan)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from raasta.models.base import Detection
from raasta.training.contest import verdict
from raasta.training.evaluate import (
    GroundTruth,
    coco_documents,
    coco_metrics,
    dataset_classes,
    evaluate_detector,
    evaluate_on_coco,
    read_split,
    time_detector,
)

CLASSES = ["pothole", "alligator_crack", "patch"]


def det(image_id: str, cls: str, score: float, box: tuple[float, float, float, float]) -> Detection:
    return Detection(image_id, "A", CLASSES.index(cls), cls, score, box)


TRUTH = [
    GroundTruth("a", Path("a.jpg"), 100, 100, [(0, 10, 10, 30, 30), (1, 50, 50, 90, 90)]),
    GroundTruth("b", Path("b.jpg"), 100, 100, [(0, 0, 0, 20, 20)]),
    GroundTruth("c", Path("c.jpg"), 100, 100, []),  # background image
]
OPERATING = {"pothole": 0.5, "alligator_crack": 0.5, "patch": 0.5}


def test_perfect_predictions_score_one_and_absent_classes_are_none() -> None:
    pytest.importorskip("pycocotools")
    preds = {
        "a": [
            det("a", "pothole", 0.9, (10, 10, 30, 30)),
            det("a", "alligator_crack", 0.8, (50, 50, 90, 90)),
        ],
        "b": [det("b", "pothole", 0.7, (0, 0, 20, 20))],
    }
    m = coco_metrics(*coco_documents(TRUTH, preds, CLASSES), CLASSES, OPERATING)
    assert m["per_class"]["patch"] is None  # no ground truth: never a zero
    for c in ("pothole", "alligator_crack"):
        assert m["per_class"][c]["ap50"] == pytest.approx(1.0) and m["per_class"][c][
            "ap50_95"
        ] == pytest.approx(1.0)
        assert (
            m["per_class"][c]["operating"]["precision"] == 1.0
            and m["per_class"][c]["operating"]["recall"] == 1.0
        )
    assert (
        m["overall"]["classes_with_ground_truth"] == 2 and m["n_boxes"] == 3 and m["n_images"] == 3
    )


def test_false_positive_on_background_and_a_low_score_miss() -> None:
    pytest.importorskip("pycocotools")
    preds = {
        "a": [det("a", "pothole", 0.9, (10, 10, 30, 30))],
        "b": [det("b", "pothole", 0.3, (0, 0, 20, 20))],  # right box, under the operating threshold
        "c": [
            det("c", "pothole", 0.95, (40, 40, 60, 60))
        ],  # false alarm on the background image, ranked first
    }
    m = coco_metrics(*coco_documents(TRUTH, preds, CLASSES), CLASSES, OPERATING)["per_class"][
        "pothole"
    ]
    # ranked: FP (0.95), TP (0.9), TP (0.3): precision 1/2 at recall 0.5, 2/3 at recall 1 -> AP50 = 2/3 (101-point)
    assert m["ap50"] == pytest.approx(2 / 3, abs=0.01)
    assert m["operating"] == {
        "threshold": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "n_pred": 2,
        "n_tp": 1,
    }
    assert m["best_f1"]["recall"] == 1.0 and m["best_f1"]["threshold"] == pytest.approx(0.3)


def test_box_with_poor_overlap_counts_at_iou_05_only_when_it_overlaps_enough() -> None:
    pytest.importorskip("pycocotools")
    shifted = {
        "a": [det("a", "alligator_crack", 0.9, (55, 55, 95, 95))]
    }  # IoU 0.62 with (50,50,90,90)
    m = coco_metrics(*coco_documents(TRUTH, shifted, CLASSES), CLASSES, OPERATING)["per_class"][
        "alligator_crack"
    ]
    assert m["ap50"] == pytest.approx(1.0) and m["ap50_95"] < 0.5


def test_no_predictions_at_all_gives_zero_not_an_error() -> None:
    pytest.importorskip("pycocotools")
    m = coco_metrics(*coco_documents(TRUTH, {}, CLASSES), CLASSES, OPERATING)
    assert (
        m["per_class"]["pothole"]["ap50"] == 0.0
        and m["per_class"]["pothole"]["operating"]["n_pred"] == 0
    )


def test_unknown_prediction_class_is_refused() -> None:
    bad = Detection("a", "A", 9, "manhole", 0.5, (0, 0, 1, 1))
    with pytest.raises(ValueError, match="manhole"):
        coco_documents(TRUTH, {"a": [bad]}, CLASSES)


def write_dataset(root: Path) -> None:
    import cv2

    (root / "images" / "test").mkdir(parents=True)
    (root / "labels" / "test").mkdir(parents=True)
    (root / "data.yaml").write_text('train: images/train\nval: images/val\ntest: images/test\nnc: 3\n'
                                    f'names: {CLASSES}\n'.replace("'", '"'))  # fmt: skip
    cv2.imwrite(str(root / "images" / "test" / "x1.jpg"), np.zeros((40, 80, 3), np.uint8))
    (root / "labels" / "test" / "x1.txt").write_text("0 0.5 0.5 0.25 0.5\n")  # box (30,10)-(50,30)
    cv2.imwrite(str(root / "images" / "test" / "x2.jpg"), np.zeros((40, 80, 3), np.uint8))
    (root / "labels" / "test" / "x2.txt").write_text("")


def test_read_split_and_evaluate_a_detector_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    pytest.importorskip("cv2")
    write_dataset(tmp_path)
    assert dataset_classes(tmp_path) == CLASSES
    truth = read_split(tmp_path, "test")
    assert [(g.image_id, g.width, g.height) for g in truth] == [("x1", 80, 40), ("x2", 80, 40)]
    assert truth[0].boxes[0] == pytest.approx((0, 30.0, 10.0, 50.0, 30.0))

    class Fake:
        classes = CLASSES

        def __init__(self) -> None:
            self.conf: list[Any] = []

        def predict_arrays(self, images: Any, ids: Any, conf: Any) -> list[list[Detection]]:
            self.conf.append(conf)
            return [[det(ids[0], "pothole", 0.8, (30, 10, 50, 30))] if ids[0] == "x1" else []]

    fake = Fake()
    m = evaluate_detector(fake, tmp_path, "test", OPERATING)
    assert m["per_class"]["pothole"]["ap50"] == pytest.approx(1.0)
    assert fake.conf[0] == dict.fromkeys(CLASSES, 0.001)  # predictions at the score floor
    fake.classes = ["pothole"]
    with pytest.raises(ValueError, match="differ"):
        evaluate_detector(fake, tmp_path, "test", OPERATING)


def test_evaluate_on_coco_keeps_category_ids_ignores_crowds_and_switches_other_classes_off(
    tmp_path: Path,
) -> None:
    import json

    pytest.importorskip("pycocotools")
    cv2 = pytest.importorskip("cv2")
    for name in ("1.jpg", "2.jpg"):
        cv2.imwrite(str(tmp_path / name), np.zeros((50, 60, 3), np.uint8))
    doc = {
        "images": [{"id": 2, "file_name": "2.jpg", "width": 60, "height": 50},
                   {"id": 1, "file_name": "1.jpg", "width": 60, "height": 50}],
        "categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}, {"id": 5, "name": "airplane"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 3, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [0, 0, 50, 40], "area": 2000, "iscrowd": 1},
            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [5, 5, 10, 30], "area": 300, "iscrowd": 0},
            {"id": 4, "image_id": 2, "category_id": 5, "bbox": [0, 0, 5, 5], "area": 25, "iscrowd": 0},
        ],
    }  # fmt: skip
    (tmp_path / "ann.json").write_text(json.dumps(doc))
    names = ["person", "bicycle", "car", "airplane"]

    class Fake:
        classes = names

        def __init__(self) -> None:
            self.conf: list[Any] = []

        def predict_arrays(self, images: Any, ids: Any, conf: Any) -> list[list[Detection]]:
            self.conf.append(conf)
            hits = {
                "1": [
                    ("car", 0.9, (10, 10, 30, 30)),
                    ("person", 0.8, (1, 1, 49, 39)),
                ],  # 2nd: on the crowd
                "2": [("person", 0.7, (5, 5, 15, 35)), ("airplane", 0.9, (0, 0, 5, 5))],
            }[ids[0]]
            return [[Detection(ids[0], "V", names.index(c), c, s, b) for c, s, b in hits]]

    fake = Fake()
    m = evaluate_on_coco(
        fake, tmp_path, tmp_path / "ann.json", ["person", "car"], {"person": 0.5, "car": 0.5}
    )
    assert fake.conf[0] == {"person": 0.001, "bicycle": 1.01, "car": 0.001, "airplane": 1.01}
    person, car = m["per_class"]["person"], m["per_class"]["car"]
    assert (
        person["n_gt"] == 1 and car["n_gt"] == 1 and m["n_boxes"] == 2
    )  # the crowd is not a box to find
    assert person["ap50"] == pytest.approx(1.0) and car["ap50"] == pytest.approx(1.0)
    assert (
        person["operating"]["n_pred"] == 1
    )  # the detection on the crowd region is ignored, not a false positive
    assert car["ap50_95_by_size"]["small"] is not None and car["ap50_95_by_size"]["large"] is None
    with pytest.raises(ValueError, match="truck"):
        evaluate_on_coco(fake, tmp_path, tmp_path / "ann.json", ["truck"], {"truck": 0.5})


def test_read_split_refuses_bad_labels(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    write_dataset(tmp_path)
    (tmp_path / "labels" / "test" / "x2.txt").write_text("7 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError, match="class id 7"):
        read_split(tmp_path, "test")
    (tmp_path / "labels" / "test" / "x2.txt").unlink()
    with pytest.raises(FileNotFoundError, match="label file missing"):
        read_split(tmp_path, "test")


def test_time_detector_reports_latency_after_warmup() -> None:
    calls = []

    class Slow:
        def predict_arrays(self, images: Any, ids: Any, conf: Any) -> list[list[Detection]]:
            calls.append(ids[0])
            return [[]]

    t = time_detector(Slow(), [np.zeros((2, 2, 3), np.uint8)] * 15, {}, warmup=5)
    assert t["n"] == 10 and calls[:5] == ["warmup"] * 5 and t["median_ms"] >= 0
    with pytest.raises(ValueError):
        time_detector(Slow(), [np.zeros((2, 2, 3), np.uint8)] * 5, {}, warmup=5)


def result(ap: dict[str, float | None], ms: float) -> dict[str, Any]:
    return {"eval": {"t": {"per_class": {c: None if v is None else {"ap50": v} for c, v in ap.items()}}},
            "cpu": {"median_ms": ms}}  # fmt: skip


def test_verdict_needs_every_class_and_the_speed_limit() -> None:
    inc = result({"pothole": 0.49, "patch": None}, 100.0)
    ok = verdict(inc, result({"pothole": 0.50, "patch": None}, 140.0), ["t"], 0.0, 1.5)
    assert ok["passed"] and ok["cpu_slowdown"] == pytest.approx(1.4)
    worse = verdict(inc, result({"pothole": 0.48, "patch": None}, 160.0), ["t"], 0.0, 1.5)
    assert not worse["passed"] and len(worse["failures"]) == 2
    assert verdict(inc, result({"pothole": 0.48, "patch": None}, 100.0), ["t"], 0.02, 1.5)["passed"]
    with pytest.raises(ValueError, match="ground truth"):
        verdict(inc, result({"pothole": None, "patch": None}, 100.0), ["t"], 0.0, 1.5)
