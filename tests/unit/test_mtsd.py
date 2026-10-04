"""MTSD reader, sign-type rules and the Model B builder (task C5), on a tiny synthetic COCO copy."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from raasta.core.config import Config, default_config_dir, load_config
from raasta.training.convert import mtsd
from raasta.training.convert.mtsd import convert_model_b, read_mtsd, sign_type_of

FIXED = datetime(2026, 1, 1, tzinfo=UTC)
CATS = [
    "other-sign",
    "warning--curve-left--g1",
    "regulatory--maximum-speed-limit-60--g1",
    "regulatory--end-of-maximum-speed-limit-30--g2",
]


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


def write_jpg(path: Path) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((48, 64, 3), 100, np.uint8))


def make_mtsd(root: Path, sizes: dict[str, int]) -> None:
    for folder, n in sizes.items():
        images, anns = [], []
        for i in range(n):
            name = f"{folder}_{i:03d}.jpg"
            write_jpg(root / folder / name)
            images.append({"id": i, "file_name": name, "width": 64, "height": 48})
            anns.append({"image_id": i, "category_id": i % len(CATS), "bbox": [4, 4, 20, 10]})
        (root / folder).mkdir(exist_ok=True)
        (root / folder / "_annotations.coco.json").write_text(
            json.dumps(
                {
                    "images": images,
                    "annotations": anns,
                    "categories": [{"id": k, "name": c} for k, c in enumerate(CATS)],
                }
            )
        )


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("warning--curve-left--g2", "curve_left"), ("warning--curve-right--g1", "curve_right"),
        ("warning--hairpin-curve-left--g3", "hairpin"), ("warning--double-reverse-curve-right--g1", "reverse_bend"),
        ("warning--double-curve-first-left--g2", "reverse_bend"), ("warning--winding-road-first-left--g1", "series_of_bends"),
        ("complementary--chevron-left--g1", "chevron"), ("warning--school-zone--g2", "school_ahead"),
        ("warning--junction-with-a-side-road-acute-right--g1", "side_road"), ("warning--crossroads--g1", "cross_road"),
        ("warning--t-roads--g1", "t_junction"), ("warning--narrow-bridge--g3", "narrow_bridge"),
        ("regulatory--maximum-speed-limit-60--g1", "speed_limit"), ("warning--railroad-crossing--g3", "level_crossing"),
        ("warning--slippery-road-surface--g1", "other_warning"), ("regulatory--yield--g1", "other_regulatory"),
        ("information--bus-stop--g1", "informatory"), ("other-sign", None), ("complementary--distance--g1", None),
    ],
)  # fmt: skip
def test_sign_type_rules(category: str, expected: str | None) -> None:
    assert sign_type_of(category) == expected


def test_every_rule_targets_a_taxonomy_sign_type(cfg: Config) -> None:
    assert {kind for _, kind in mtsd.SIGN_TYPE_RULES} <= set(cfg.taxonomy.sign_types)
    assert (
        set(cfg.taxonomy.sign_types) - {kind for _, kind in mtsd.SIGN_TYPE_RULES} == set()
    )  # every type is reachable


def test_end_of_speed_limit_is_not_a_speed_limit() -> None:
    assert sign_type_of("regulatory--end-of-maximum-speed-limit-30--g2") == "other_regulatory"


def test_read_mtsd_keeps_official_splits_and_caps_by_hash(tmp_path: Path) -> None:
    make_mtsd(tmp_path, {"train": 30, "valid": 10, "test": 8})
    recs, _ = read_mtsd(tmp_path, max_images={"train": 12, "val": 4}, seed=1)
    by = {s: [r for r in recs if r.split == s] for s in ("train", "val", "test")}
    assert (len(by["train"]), len(by["val"]), len(by["test"])) == (12, 4, 8)
    again, _ = read_mtsd(tmp_path, max_images={"train": 12, "val": 4}, seed=1)
    assert [r.key for r in again] == [r.key for r in recs]  # the same images every time
    other, _ = read_mtsd(tmp_path, max_images={"train": 12, "val": 4}, seed=2)
    assert {r.key for r in other if r.split == "train"} != {r.key for r in by["train"]}
    assert all(
        b.name == "traffic_sign" for r in recs for b in r.boxes
    )  # every category is one class


def test_model_b_dataset_combines_signs_and_faded_lines(cfg: Config, tmp_path: Path) -> None:
    make_mtsd(tmp_path / "mtsd", {"train": 20, "valid": 5, "test": 5})
    rdd = tmp_path / "rdd" / "India"
    for i in range(6):
        write_jpg(rdd / "train" / "images" / f"India_{i:06d}.jpg")
        x = rdd / "train" / "annotations" / "xmls" / f"India_{i:06d}.xml"
        x.parent.mkdir(parents=True, exist_ok=True)
        obj = (
            "<object><name>D44</name><bndbox><xmin>1</xmin><ymin>30</ymin><xmax>60</xmax><ymax>40</ymax></bndbox></object>"
            if i < 4
            else ""
        )
        x.write_text(
            f"<annotation><size><width>64</width><height>48</height></size>{obj}</annotation>"
        )
    m = convert_model_b(
        tmp_path / "b",
        cfg,
        mtsd_root=tmp_path / "mtsd",
        rdd_root=tmp_path / "rdd",
        seed=0,
        created_at=FIXED,
    )
    total = sum(sum(c.values()) for c in m.boxes_per_class.values())
    assert (
        total == 30 + 4
    )  # 30 sign boxes (one per MTSD image) and 4 faded lines; the two RDD images with no box are left out
    got = {
        k: sum(c.get(k, 0) for c in m.boxes_per_class.values())
        for k in ("traffic_sign", "marking_faded", "crash_barrier", "delineator")
    }
    assert got == {"traffic_sign": 30, "marking_faded": 4, "crash_barrier": 0, "delineator": 0}
    assert (
        m.licence_tier == "poc"
        and "CC BY-NC-SA" in m.licence
        and m.classes == cfg.taxonomy.model_b.classes
    )
    assert any("crash_barrier" in n for n in m.notes)  # the gap is written into the manifest
    for s in ("val", "test"):  # MTSD's official splits are kept
        assert {
            p.stem for p in (tmp_path / "b" / "images" / s).iterdir() if p.stem.startswith("mtsd")
        } <= {f"mtsd_{s_}_{i:03d}" for s_ in ("valid", "test") for i in range(5)}
    with pytest.raises(ValueError, match="at least one"):
        convert_model_b(tmp_path / "c", cfg)
