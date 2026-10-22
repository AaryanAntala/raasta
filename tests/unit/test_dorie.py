"""DORIE converter: id order read from the data, class map, official splits, per-detector subsets."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from raasta.core.config import Config, default_config_dir, load_config
from raasta.training.convert import dorie

pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


def tree(root: Path) -> Path:
    import cv2
    import numpy as np

    lines = {
        "train": [
            "1 0.5 0.5 0.01 0.02",
            "2 0.3 0.3 0.02 0.02",
            "8 0.5 0.6 0.4 0.1",
            "9 0.5 0.8 1 0.4",
            "0 0.1 0.5 0.01 0.02",
        ],
        "val": ["5 0.5 0.5 0.02 0.02", "6 0.5 0.5 0.1 0.1"],
        "test": [],
    }
    for split, rows in lines.items():
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        cv2.imwrite(str(root / "images" / split / "GPAE0001.JPG"), np.zeros((40, 50, 3), np.uint8))
        (root / "labels" / split / "GPAE0001.txt").write_text("\n".join(rows) + "\n")
    return root


def test_the_class_map_covers_exactly_the_ids_in_the_data(cfg: Config) -> None:
    cmap = cfg.taxonomy.datasets["dorie"].class_map
    assert set(cmap) == set(dorie.CLASS_NAMES) and len(dorie.CLASS_NAMES) == 10
    assert (
        dorie.CLASS_NAMES[8] == "guardrail" and dorie.CLASS_NAMES[9] == "road"
    )  # not the record's listed order
    assert cmap["guardrail"].cls == "crash_barrier" and cmap["delineator"].cls == "delineator"
    assert cmap["bollard"].model == "drop" and cmap["road"].model == "drop"


def test_records_keep_official_splits_and_map_classes(cfg: Config, tmp_path: Path) -> None:
    recs, dropped = dorie.read_records(tree(tmp_path), cfg)
    by = {r.split: r for r in recs}
    assert sorted(by) == ["test", "train", "val"] and by["train"].key == "dorie_train_GPAE0001"
    assert [b.name for b in by["train"].boxes] == ["delineator", "traffic_sign", "crash_barrier"]
    assert by["train"].boxes[2].x1 == pytest.approx(15.0) and by["train"].boxes[
        2
    ].y2 == pytest.approx(26.0)
    assert [b.name for b in by["val"].boxes] == ["traffic_sign"] and by["test"].boxes == []
    assert dropped == Counter({"road": 1, "bollard": 1, "car": 1})


def test_convert_writes_one_class_subset(cfg: Config, tmp_path: Path) -> None:
    m = dorie.convert(tree(tmp_path / "src"), tmp_path / "out", cfg, ["crash_barrier"])
    assert m.classes == ["crash_barrier"] and m.boxes_per_class == {"train": {"crash_barrier": 1}}
    assert m.n_images == {"train": 1, "val": 1, "test": 1} and m.licence == "CC-BY-4.0"
    assert (
        (tmp_path / "out" / "labels" / "train" / "dorie_train_GPAE0001.txt")
        .read_text()
        .startswith("0 0.5")
    )
    with pytest.raises(dorie.DorieError, match="not Model B"):
        dorie.convert(tmp_path / "src", tmp_path / "o2", cfg, ["pothole"])


def test_bad_labels_are_errors(cfg: Config, tmp_path: Path) -> None:
    root = tree(tmp_path)
    (root / "labels" / "test" / "GPAE0001.txt").write_text("12 0.5 0.5 0.1 0.1\n")
    with pytest.raises(dorie.DorieError, match="class id 12"):
        dorie.read_records(root, cfg)
    (root / "labels" / "test" / "GPAE0001.txt").unlink()
    with pytest.raises(dorie.DorieError, match="label file missing"):
        dorie.read_records(root, cfg)
