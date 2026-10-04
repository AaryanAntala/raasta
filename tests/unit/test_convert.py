"""Dataset converters (task C1): class counts match the source, no image in two splits, deterministic."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from raasta.core.config import Config, DatasetClassMap, default_config_dir, load_config
from raasta.training.convert import rdd2022
from raasta.training.convert.common import (
    Box,
    ImageRecord,
    background_subset,
    clip_box,
    split_of,
    write_yolo_dataset,
    yolo_line,
)
from raasta.training.convert.generic import ClassMapError, read_coco, read_yolo_dataset

FIXED = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


# ------------------------------------------------------------------ helpers
def write_jpg(path: Path, w: int = 64, h: int = 48) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 90, np.uint8))


def write_xml(
    path: Path, w: int, h: int, objs: list[tuple[str, float, float, float, float]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(
        f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
        for n, a, b, c, d in objs
    )
    path.write_text(
        f"<annotation><size><width>{w}</width><height>{h}</height><depth>3</depth></size>{body}</annotation>"
    )


def rdd_tree(
    root: Path, spec: dict[str, list[list[tuple[str, float, float, float, float]]]]
) -> Path:
    """``spec[country]`` is one list of boxes per image."""
    for country, images in spec.items():
        for i, objs in enumerate(images):
            stem = f"{country}_{i:06d}"
            write_jpg(root / country / "train" / "images" / f"{stem}.jpg")
            write_xml(
                root / country / "train" / "annotations" / "xmls" / f"{stem}.xml", 64, 48, objs
            )
    return root


def sample_spec(n: int = 60) -> dict[str, list[list[tuple[str, float, float, float, float]]]]:
    cycle = [
        [("D40", 5, 5, 20, 20)],
        [("D00", 1, 1, 30, 10), ("D20", 10, 10, 40, 40)],
        [("D44", 0, 30, 60, 40), ("D10", 2, 2, 12, 12)],
        [("D43", 1, 1, 9, 9)],  # only a dropped class: background for A, absent from B
        [("D01", 3, 3, 9, 9), ("D40", 30, 30, 50, 45)],
        [],
    ]
    return {
        "India": [cycle[i % len(cycle)] for i in range(n)],
        "Japan": [cycle[(i + 1) % len(cycle)] for i in range(n // 2)],
    }


def source_counts(
    spec: dict[str, list[list[tuple[str, float, float, float, float]]]],
) -> Counter[str]:
    return Counter(o[0] for images in spec.values() for objs in images for o in objs)


def listed(out: Path, split: str) -> set[str]:
    return {p.stem for p in (out / "images" / split).iterdir()}


# ------------------------------------------------------------------ rdd2022
def test_counts_match_the_source_and_images_are_in_one_split(cfg: Config, tmp_path: Path) -> None:
    spec = sample_spec()
    src = rdd_tree(tmp_path / "src", spec)
    out = tmp_path / "out"
    m = rdd2022.convert(src, out, cfg, seed=1, background_fraction=1.0, created_at=FIXED)
    truth = source_counts(spec)
    a_total = Counter()
    for split_counts in m["A"].boxes_per_class.values():
        a_total.update(split_counts)
    assert a_total == Counter(
        pothole=truth["D40"],
        longitudinal_crack=truth["D00"],
        alligator_crack=truth["D20"],
        transverse_crack=truth["D10"],
    )
    b_total = Counter()
    for split_counts in m["B"].boxes_per_class.values():
        b_total.update(split_counts)
    assert b_total == Counter(marking_faded=truth["D44"])
    assert m["A"].dropped_classes == {c: truth[c] for c in ("D43", "D01")}  # counted, not hidden
    for role in ("model_a", "model_b"):
        sets = [listed(out / role, s) for s in ("train", "val", "test")]
        assert sum(len(s) for s in sets) == len(set().union(*sets))  # no image in two splits
        assert sum(map(len, sets)) == sum(
            (m["A"] if role == "model_a" else m["B"]).n_images.values()
        )
    assert sum(m["A"].n_images.values()) == sum(
        len(v) for v in spec.values()
    )  # background_fraction=1 keeps every image
    for s in ("train", "val", "test"):  # an image has the same split for Model A and Model B
        assert listed(out / "model_b", s) <= listed(out / "model_a", s)


def test_label_files_are_normalised_yolo(cfg: Config, tmp_path: Path) -> None:
    src = rdd_tree(tmp_path / "src", {"India": [[("D40", 8, 6, 24, 18), ("D20", 0, 0, 64, 48)]]})
    m = rdd2022.convert(src, tmp_path / "o", cfg, seed=0, background_fraction=1.0, created_at=FIXED)
    split = next(iter(m["A"].n_images))
    lines = (
        (tmp_path / "o" / "model_a" / "labels" / split / "India_India_000000.txt")
        .read_text()
        .splitlines()
    )
    assert lines == [
        "0 0.250000 0.250000 0.250000 0.250000",
        "1 0.500000 0.500000 1.000000 1.000000",
    ]  # pothole is class 0, alligator 1
    yaml_doc = yaml.safe_load((tmp_path / "o" / "model_a" / "data.yaml").read_text())
    assert yaml_doc["names"] == cfg.taxonomy.model_a.classes and yaml_doc["nc"] == 7
    # Ultralytics resolves a relative `path` against its own dataset folder, not this file: leave it out
    assert "path" not in yaml_doc and yaml_doc["train"] == "images/train"


def test_conversion_is_deterministic_and_independent_of_where_it_runs(
    cfg: Config, tmp_path: Path
) -> None:
    spec = sample_spec()
    a = rdd2022.convert(
        rdd_tree(tmp_path / "s1", spec), tmp_path / "o1", cfg, seed=3, created_at=FIXED
    )
    b = rdd2022.convert(
        rdd_tree(tmp_path / "s2", spec), tmp_path / "o2", cfg, seed=3, created_at=FIXED
    )
    c = rdd2022.convert(
        rdd_tree(tmp_path / "s3", spec), tmp_path / "o3", cfg, seed=4, created_at=FIXED
    )
    assert (
        a["A"].content_sha256 == b["A"].content_sha256
        and a["B"].content_sha256 == b["B"].content_sha256
    )
    assert a["A"].content_sha256 != c["A"].content_sha256  # another seed splits differently
    manifest = json.loads((tmp_path / "o1" / "model_a" / "manifest.json").read_text())
    assert (
        manifest["licence_tier"] == "poc"
        and manifest["version"] == "2022"
        and manifest["converter_version"]
    )
    assert manifest["images_per_stratum"]["train"].keys() <= {"India", "Japan"}


def test_unknown_class_and_missing_images_and_bad_size(cfg: Config, tmp_path: Path) -> None:
    src = rdd_tree(tmp_path / "bad", {"India": [[("D99", 1, 1, 9, 9)]]})
    with pytest.raises(rdd2022.ConvertError, match="D99"):
        rdd2022.convert(src, tmp_path / "o", cfg, created_at=FIXED)
    src2 = rdd_tree(tmp_path / "ok", {"India": [[("D40", 1, 1, 9, 9)], [("D40", 2, 2, 9, 9)]]})
    (src2 / "India" / "train" / "images" / "India_000001.jpg").unlink()
    m = rdd2022.convert(src2, tmp_path / "o2", cfg, background_fraction=1.0, created_at=FIXED)
    assert m["A"].skipped_images == {"image file missing": 1} and sum(m["A"].n_images.values()) == 1
    write_xml(src2 / "India" / "train" / "annotations" / "xmls" / "India_000000.xml", 0, 0, [])
    with pytest.raises(rdd2022.ConvertError, match="bad image size"):
        rdd2022.convert(src2, tmp_path / "o3", cfg, created_at=FIXED)
    with pytest.raises(rdd2022.ConvertError, match="no <country>"):
        rdd2022.convert(tmp_path / "empty", tmp_path / "o4", cfg)


def test_only_filters_countries_and_names_the_dataset(cfg: Config, tmp_path: Path) -> None:
    src = rdd_tree(tmp_path / "s", sample_spec(12))
    m = rdd2022.convert(
        src, tmp_path / "o", cfg, only=["India"], background_fraction=1.0, created_at=FIXED
    )
    assert m["A"].name == "rdd2022_india_model_a"
    assert all(set(v) == {"India"} for v in m["A"].images_per_stratum.values())


def test_boxes_are_clipped_and_degenerate_boxes_dropped(cfg: Config, tmp_path: Path) -> None:
    src = rdd_tree(
        tmp_path / "s",
        {"India": [[("D40", -5, -5, 20, 20), ("D40", 30, 30, 31, 31), ("D40", 70, 10, 90, 20)]]},
    )
    m = rdd2022.convert(src, tmp_path / "o", cfg, background_fraction=1.0, created_at=FIXED)
    assert m["A"].degenerate_boxes == 2  # a 1 px box, and a box entirely outside the image
    assert sum(sum(c.values()) for c in m["A"].boxes_per_class.values()) == 1


# ------------------------------------------------------------------ common pieces
def test_split_is_stable_proportional_and_validated() -> None:
    assert split_of("img_1", 5) == split_of("img_1", 5)
    groups = [f"g{i}" for i in range(4000)]
    counts = Counter(split_of(g, 0) for g in groups)
    assert counts["train"] / 4000 == pytest.approx(0.8, abs=0.03) and counts[
        "val"
    ] / 4000 == pytest.approx(0.1, abs=0.02)
    before = {g: split_of(g, 0) for g in groups[:100]}
    assert {
        g: split_of(g, 0) for g in groups[:100]
    } == before  # not affected by what else is in the dataset
    assert any(split_of(g, 0) != split_of(g, 1) for g in groups[:200])
    with pytest.raises(ValueError):
        split_of("a", 0, (0.5, 0.5, 0.5))


def test_clip_and_yolo_line() -> None:
    assert clip_box(Box("a", -3, -3, 10, 10), 100, 100) == Box("a", 0, 0, 10, 10)
    assert clip_box(Box("a", 10, 10, 11, 50), 100, 100) is None  # under 2 px wide
    assert clip_box(Box("a", 50, 5, 40, 9), 100, 100) == Box("a", 40, 5, 50, 9)  # corners swapped
    assert (
        yolo_line(Box("a", 10, 20, 30, 60), 3, 100, 200) == "3 0.200000 0.200000 0.200000 0.200000"
    )


def test_background_subset_keeps_a_stable_share() -> None:
    pos = [
        ImageRecord(f"p{i}", Path("x.jpg"), 10, 10, f"p{i}", boxes=[Box("a", 0, 0, 5, 5)])
        for i in range(10)
    ]
    neg = [ImageRecord(f"n{i}", Path("x.jpg"), 10, 10, f"n{i}") for i in range(100)]
    kept = background_subset([*pos, *neg], 0.1, seed=0)
    assert sum(1 for r in kept if not r.boxes) == 1 and sum(1 for r in kept if r.boxes) == 10
    assert [r.key for r in kept] == [
        r.key for r in background_subset([*neg, *pos], 0.1, seed=0)
    ]  # order of input does not matter
    assert (
        len(background_subset([*pos, *neg], 0.0, 0)) == 10
        and len(background_subset([*pos, *neg], 1.0, 0)) == 110
    )


def test_writer_refuses_duplicates_unknown_classes_and_missing_splits(tmp_path: Path) -> None:
    write_jpg(tmp_path / "a.jpg")
    kw: dict[str, Any] = {
        "name": "n",
        "version": "1",
        "source": "s",
        "licence": "l",
        "licence_tier": "poc",
        "role": "A",
        "seed": 0,
        "link": False,
    }

    def rec(k: str, boxes: tuple[Box, ...] | list[Box] = (), split: str = "train") -> ImageRecord:
        return ImageRecord(k, tmp_path / "a.jpg", 64, 48, k, split=split, boxes=list(boxes))

    with pytest.raises(ValueError, match="duplicate"):
        write_yolo_dataset([rec("x"), rec("x")], ["c"], tmp_path / "o1", **kw)
    with pytest.raises(ValueError, match="not in"):
        write_yolo_dataset([rec("x", [Box("zzz", 1, 1, 9, 9)])], ["c"], tmp_path / "o2", **kw)
    with pytest.raises(ValueError, match="split"):
        write_yolo_dataset([rec("x", split="holdout")], ["c"], tmp_path / "o3", **kw)
    m = write_yolo_dataset(
        [rec("x", [Box("c", 1, 1, 9, 9)])], ["c"], tmp_path / "o4", **kw
    )  # copy mode
    assert not (tmp_path / "o4" / "images" / "train" / "x.jpg").is_symlink() and m.n_images == {
        "train": 1
    }


# ------------------------------------------------------------------ generic YOLO and COCO imports
CMAP = {
    "pothole": DatasetClassMap(model="A", cls="pothole"),
    "crack": DatasetClassMap(model="A", cls="longitudinal_crack"),
    "sign": DatasetClassMap(model="B", cls="traffic_sign"),
    "car": DatasetClassMap(model="drop"),
}


def yolo_export(root: Path) -> None:
    (root).mkdir(parents=True)
    (root / "data.yaml").write_text("names: ['pothole', 'crack', 'sign', 'car']\n")
    for folder, rows in {
        "train": ["0 0.5 0.5 0.2 0.2", "2 0.25 0.25 0.1 0.1", "3 0.9 0.9 0.1 0.1"],
        "valid": ["1 0.5 0.5 0.5 0.5"],
    }.items():
        write_jpg(root / folder / "images" / "im1.jpg", 100, 100)
        (root / folder / "labels").mkdir(parents=True)
        (root / folder / "labels" / "im1.txt").write_text("\n".join(rows) + "\n")


def test_yolo_import_maps_drops_and_keeps_official_splits(tmp_path: Path) -> None:
    yolo_export(tmp_path / "rf")
    recs, dropped = read_yolo_dataset(tmp_path / "rf", CMAP, "A", prefix="rf")
    assert {r.split for r in recs} == {"train", "val"} and len(recs) == 2
    train = next(r for r in recs if r.split == "train")
    assert [b.name for b in train.boxes] == ["pothole"] and train.boxes[0] == Box(
        "pothole", 40, 40, 60, 60
    )
    assert dropped == {"sign": 1, "car": 1}  # the sign belongs to Model B; the car is dropped
    b_recs, _ = read_yolo_dataset(tmp_path / "rf", CMAP, "B", prefix="rf", keep_splits=False)
    assert all(r.split is None for r in b_recs) and [b.name for r in b_recs for b in r.boxes] == [
        "traffic_sign"
    ]


def test_unmapped_class_is_an_error_not_silence(tmp_path: Path) -> None:
    yolo_export(tmp_path / "rf")
    partial = {k: v for k, v in CMAP.items() if k != "crack"}
    with pytest.raises(ClassMapError, match="crack"):
        read_yolo_dataset(tmp_path / "rf", partial, "A", prefix="rf")


def test_coco_import(tmp_path: Path) -> None:
    write_jpg(tmp_path / "imgs" / "a.jpg", 200, 100)
    doc = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}],
        "categories": [{"id": 7, "name": "pothole"}, {"id": 8, "name": "car"}],
        "annotations": [
            {"image_id": 1, "category_id": 7, "bbox": [20, 10, 40, 30]},
            {"image_id": 1, "category_id": 8, "bbox": [0, 0, 5, 5]},
        ],
    }
    (tmp_path / "c.json").write_text(json.dumps(doc))
    recs, dropped = read_coco(
        tmp_path / "c.json", tmp_path / "imgs", CMAP, "A", prefix="co", split="test"
    )
    assert (
        recs[0].boxes == [Box("pothole", 20, 10, 60, 40)]
        and recs[0].split == "test"
        and dropped == {"car": 1}
    )


def test_dataset_entries_in_config_are_validated(cfg: Config) -> None:
    from pydantic import ValidationError

    from raasta.core.config import TaxonomyConfig

    data = cfg.taxonomy.model_dump()
    data["datasets"] = {
        "x": {
            "source": "s",
            "licence": "l",
            "licence_tier": "poc",
            "class_map": {"c": {"model": "A", "cls": "not_a_class"}},
        }
    }
    with pytest.raises(ValidationError, match="unknown class"):
        TaxonomyConfig(**data)


# ------------------------------------------------------------------ the real India download (skipped when absent)
REAL = Path(__file__).resolve().parents[2] / "data" / "raw" / "rdd2022_india"


@pytest.mark.skipif(
    not (REAL / "India" / "train" / "annotations" / "xmls").is_dir(),
    reason="RDD2022 India not downloaded",
)
def test_real_rdd2022_india_counts_reconcile(cfg: Config, tmp_path: Path) -> None:
    src_counts: Counter[str] = Counter()
    for x in (REAL / "India" / "train" / "annotations" / "xmls").glob("*.xml"):
        src_counts.update(o[0] for o in rdd2022.parse_voc(x)[2])
    m = rdd2022.convert(REAL, tmp_path, cfg, seed=0, background_fraction=1.0, created_at=FIXED)
    got = Counter()
    for c in m["A"].boxes_per_class.values():
        got.update(c)
    assert (
        got["pothole"] == src_counts["D40"]
        and got["alligator_crack"] == src_counts["D20"]
        and got["longitudinal_crack"] == src_counts["D00"]
    )
    assert (
        sum(m["B"].boxes_per_class[s].get("marking_faded", 0) for s in m["B"].boxes_per_class)
        == src_counts["D44"]
    )
    assert m["A"].dropped_classes == {
        c: src_counts[c] for c in ("D01", "D11", "D43", "D50", "D0w0")
    }
    assert sum(m["A"].n_images.values()) == 7706


def test_large_images_are_downscaled_and_labels_stay_valid(tmp_path: Path) -> None:
    import cv2

    big = tmp_path / "big.jpg"
    cv2.imwrite(str(big), np.full((300, 600, 3), 80, np.uint8))
    rec = ImageRecord("big", big, 600, 300, "g", split="train", boxes=[Box("c", 150, 75, 450, 225)])
    m = write_yolo_dataset(
        [rec],
        ["c"],
        tmp_path / "o",
        name="n",
        version="1",
        source="s",
        licence="l",
        licence_tier="poc",
        role="B",
        seed=0,
        resize_max_side=200,
    )
    small = cv2.imread(str(tmp_path / "o" / "images" / "train" / "big.jpg"))
    assert small.shape[:2] == (100, 200)  # long side 200, aspect ratio kept
    assert (
        tmp_path / "o" / "labels" / "train" / "big.txt"
    ).read_text().strip() == "0 0.500000 0.500000 0.500000 0.500000"  # centred, half size
    assert m.n_images == {"train": 1}
