"""Classifier C data and training (task C6): crops, splits, caps, oversampling, metrics, no flips."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

from raasta.models.crops import CROP_PX, square_box, square_crop
from raasta.training.convert.sign_crops import MIN_SIDE_PX, build, plan_items
from raasta.training.train_detector import TrainSettings, classification_report, train_classifier


# ------------------------------------------------------------------ the shared crop
def test_square_box_pads_centres_and_stays_inside() -> None:
    a, b, c, d = square_box((100.0, 100.0, 140.0, 120.0), 1000, 1000)
    assert c - a == d - b == 52  # longer side 40 plus 15 % on each side
    assert (a + c) / 2 == 120 and (b + d) / 2 == 110  # centred on the box
    a, b, c, d = square_box(
        (0.0, 0.0, 30.0, 30.0), 1000, 1000
    )  # at the corner: shifted inside, same size
    assert (a, b) == (0, 0) and c - a == d - b == 39
    a, b, c, d = square_box(
        (0.0, 0.0, 900.0, 100.0), 200, 100
    )  # bigger than the image: clipped to it
    assert (c - a, d - b) == (100, 100)


def test_square_crop_size_and_content() -> None:
    img = np.zeros((200, 300, 3), np.uint8)
    img[50:100, 150:200] = 255  # the sign
    crop = square_crop(img, (150.0, 50.0, 200.0, 100.0))
    assert (
        crop.shape == (CROP_PX, CROP_PX, 3)
        and crop[CROP_PX // 2, CROP_PX // 2].min() == 255
        and crop[0, 0].max() == 0
    )


# ------------------------------------------------------------------ planning and writing
CATS = [
    "warning--curve-left--g1",
    "warning--curve-right--g1",
    "other-sign",
    "regulatory--yield--g1",
]


def make_mtsd(root: Path, n_train: int = 40, n_valid: int = 8) -> None:
    import cv2

    for folder, n in (("train", n_train), ("valid", n_valid)):
        images, anns = [], []
        for i in range(n):
            name = f"{folder}{i:03d}.jpg"
            img = np.full((400, 600, 3), 60, np.uint8)
            img[100:180, 100:180] = (
                200 if i % 2 == 0 else 90
            )  # the left-curve and right-curve signs look different
            (root / folder).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / folder / name), img)
            images.append({"id": i, "file_name": name, "width": 600, "height": 400})
            anns.append(
                {"id": 10 * i, "image_id": i, "category_id": i % 2, "bbox": [100, 100, 80, 80]}
            )
            anns.append(
                {"id": 10 * i + 1, "image_id": i, "category_id": 2, "bbox": [300, 100, 80, 80]}
            )  # other-sign: no type
            anns.append(
                {"id": 10 * i + 2, "image_id": i, "category_id": 3, "bbox": [400, 300, 20, 20]}
            )  # too small
        (root / folder / "_annotations.coco.json").write_text(
            json.dumps(
                {
                    "images": images,
                    "annotations": anns,
                    "categories": [{"id": k, "name": c} for k, c in enumerate(CATS)],
                }
            )
        )


def test_plan_items_maps_skips_and_splits(tmp_path: Path) -> None:
    make_mtsd(tmp_path)
    items = plan_items(tmp_path, seed=0, cap_train=1000, cap_val=1000)
    assert {it.label for it in items} == {
        "curve_left",
        "curve_right",
    }  # other-sign has no type; small box skipped
    assert MIN_SIDE_PX > 20
    test = [it for it in items if it.split == "test"]
    assert len(test) == 8 and all(it.image.parent.name == "valid" for it in test)
    trainval = {it.image.name: it.split for it in items if it.split != "test"}
    assert set(trainval.values()) <= {"train", "val"} and all(
        it.image.parent.name == "train" for it in items if it.split != "test"
    )
    capped = plan_items(tmp_path, seed=0, cap_train=3, cap_val=1000)
    per = {
        lab: sum(1 for it in capped if it.split == "train" and it.label == lab)
        for lab in ("curve_left", "curve_right")
    }
    assert per == {"curve_left": 3, "curve_right": 3}
    assert [it.ann_id for it in capped] == [
        it.ann_id for it in plan_items(tmp_path, seed=0, cap_train=3, cap_val=1000)
    ]


def test_build_writes_imagefolder_and_oversamples(tmp_path: Path) -> None:
    make_mtsd(tmp_path / "mtsd")
    m = build(
        tmp_path / "mtsd", tmp_path / "out", seed=0, cap_train=1000, cap_val=1000, min_train=50
    )
    for split in ("train", "test"):
        assert {p.name for p in (tmp_path / "out" / split).iterdir()} == {
            "curve_left",
            "curve_right",
        }
    n_train = {
        lab: len(list((tmp_path / "out" / "train" / lab).glob("*.jpg")))
        for lab in ("curve_left", "curve_right")
    }
    assert n_train == {"curve_left": 50, "curve_right": 50}  # topped up to min_train
    assert sum(m.counts["train"].values()) + sum(m.oversampled.values()) == 100
    assert m.counts["test"] == {"curve_left": 4, "curve_right": 4} and m.unreadable_images == 0
    import cv2

    crop = cv2.imread(str(next((tmp_path / "out" / "test" / "curve_left").glob("*.jpg"))))
    assert crop.shape == (CROP_PX, CROP_PX, 3)
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["licence_tier"] == "poc"


# ------------------------------------------------------------------ metrics and training call
def test_classification_report() -> None:
    r = classification_report(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b", "c"])
    assert r["accuracy"] == 0.75 and r["per_class"]["c"] is None
    assert r["per_class"]["a"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
    }
    assert r["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2) and r["confusions"] == {"a": {"b": 1}}


class FakeCls:
    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self, path: str) -> None:
        self.names = {0: "curve_left", 1: "curve_right"}

    def train(self, **kw: Any) -> None:
        FakeCls.calls.append(("train", kw))
        best = Path(kw["project"]) / kw["name"] / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"w")

    def predict(self, paths: list[str], **kw: Any) -> list[SimpleNamespace]:
        return [SimpleNamespace(probs=SimpleNamespace(top1=0 if "left" in p else 1)) for p in paths]


def test_train_classifier_turns_flips_off_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCls.calls = []
    mod = ModuleType("ultralytics")
    mod.YOLO = FakeCls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    monkeypatch.setitem(sys.modules, "torch", None)
    data = tmp_path / "crops"
    for split in ("train", "val", "test"):
        for lab in ("curve_left", "curve_right"):
            (data / split / lab).mkdir(parents=True)
            (data / split / lab / "x.jpg").write_bytes(b"x")
    res = train_classifier(
        TrainSettings(
            data=data,
            init_weights="yolov8s-cls.pt",
            out_dir=tmp_path / "o",
            run_name="c",
            imgsz=128,
        )
    )
    assert FakeCls.calls[0][1]["fliplr"] == 0.0
    assert res["test"]["accuracy"] == 1.0 and res["labels"] == ["curve_left", "curve_right"]
    assert (tmp_path / "o" / "c.pt").exists() and (tmp_path / "o" / "c_manifest.json").exists()
