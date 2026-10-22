"""SVRDD reading and the Model A v3 data rebuild (commercial rebuild plan; ADR-022)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from raasta.core.config import Config, default_config_dir, load_config
from raasta.training.convert import model_a_data, rdd2022, svrdd

pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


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
        f"<annotation><size><width>{w}</width><height>{h}</height></size>{body}</annotation>"
    )


def svrdd_tree(root: Path) -> Path:
    for district, lines in {
        "Chaoyang": ["0 0.5 0.5 0.2 0.2", "4 0.1 0.1 0.05 0.05", "6 0.3 0.3 0.1 0.1"],
        "Fengtai": ["3 0.5 0.5 0.5 0.5"],
        "Dongcheng": ["2 0.5 0.5 0.4 0.4", "bad line"],
    }.items():
        write_jpg(root / district / "images" / "f1.jpg", 100, 50)
        (root / district / "labels").mkdir(parents=True, exist_ok=True)
        (root / district / "labels" / "f1.txt").write_text("\n".join(lines) + "\n")
        write_jpg(
            root / district / "images" / "f2.jpg", 100, 50
        )  # no label file: a background image
    (root / "Haidian" / "images").mkdir(parents=True)
    (root / "Haidian" / "images" / "broken.jpg").write_bytes(b"not a jpeg")
    return root


def test_svrdd_classes_district_splits_drops_and_skips(tmp_path: Path) -> None:
    recs, dropped, skipped = svrdd.read_records(svrdd_tree(tmp_path / "SVRDD_YOLO"))
    by = {r.key: r for r in recs}
    assert sorted(by) == [
        f"svrdd_{d}_{s}" for d in ("Chaoyang", "Dongcheng", "Fengtai") for s in ("f1", "f2")
    ]
    assert {r.split for r in recs if "Fengtai" in r.key} == {"val"}
    assert {r.split for r in recs if "Dongcheng" in r.key} == {"test"}
    assert {r.split for r in recs if "Chaoyang" in r.key} == {"train"}
    c = by["svrdd_Chaoyang_f1"]
    assert [b.name for b in c.boxes] == [
        "longitudinal_crack",
        "patch",
    ]  # manhole (4) dropped, 6 is patch
    assert (c.boxes[0].x1, c.boxes[0].y1, c.boxes[0].x2, c.boxes[0].y2) == pytest.approx(
        (40, 20, 60, 30)
    )
    assert c.group == "Chaoyang" and c.stratum == "svrdd" and (c.width, c.height) == (100, 50)
    assert by["svrdd_Chaoyang_f2"].boxes == []
    assert dropped == Counter({"manhole_cover": 1})
    assert skipped == Counter({"unreadable image": 1, "malformed label line": 1})


def test_svrdd_unknown_class_id_is_an_error(tmp_path: Path) -> None:
    root = svrdd_tree(tmp_path / "S")
    (root / "Fengtai" / "labels" / "f1.txt").write_text("9 0.5 0.5 0.1 0.1\n")
    with pytest.raises(svrdd.SvrddError, match="class id 9"):
        svrdd.read_records(root)
    with pytest.raises(svrdd.SvrddError):
        svrdd.read_records(tmp_path / "S" / "Haidian")  # holds no <district>/images folder


def rdd_tree(root: Path) -> Path:
    cycle = [
        [("D40", 5, 5, 20, 20)],
        [("D00", 1, 1, 30, 10), ("D44", 0, 30, 60, 40)],
        [("D50", 1, 1, 9, 9)],
        [],
    ]
    for country in (*model_a_data.STREET_COUNTRIES, "China_Drone"):
        for i in range(12):
            stem = f"{country}_{i:06d}"
            write_jpg(root / country / "train" / "images" / f"{stem}.jpg")
            write_xml(
                root / country / "train" / "annotations" / "xmls" / f"{stem}.xml",
                64,
                48,
                cycle[i % 4],
            )
    return root


def test_model_a_v3_data_matches_the_kaggle_recipe(cfg: Config, tmp_path: Path) -> None:
    rdd = rdd_tree(tmp_path / "rdd")
    sv = svrdd_tree(tmp_path / "SVRDD_YOLO")
    res = model_a_data.build(rdd, sv, tmp_path / "out", cfg)
    all_keys = {
        p.stem
        for s in ("train", "val", "test")
        for p in (tmp_path / "out/all/model_a/images" / s).iterdir()
    }
    assert not any(k.startswith("China_Drone") for k in all_keys)  # drone views stay out
    assert {k for k in all_keys if k.startswith("svrdd_")} == {f"svrdd_{d}_{s}" for d in ("Chaoyang", "Dongcheng",
                                                                                          "Fengtai") for s in ("f1", "f2")}  # fmt: skip
    assert res.all.classes == cfg.taxonomy.model_a.classes and res.all.role == "A"
    assert not any(
        p.is_symlink() for p in (tmp_path / "out/all/model_a/images").rglob("*.jpg")
    )  # copies
    # the India set equals a plain India-only conversion, so its test split is the one every Model A was scored on
    plain = rdd2022.convert(rdd, tmp_path / "plain", cfg, seed=0, only=["India"], link=False)
    assert res.india.content_sha256 == plain["A"].content_sha256
    assert res.rdd_codes == {"D00": 18, "D40": 18, "D44": 18, "D50": 18} and res.unknown_codes == []
    assert res.svrdd_dropped == {"manhole_cover": 1}


def test_unknown_rdd_codes_are_dropped_and_reported_without_touching_the_config(
    cfg: Config, tmp_path: Path
) -> None:
    rdd = rdd_tree(tmp_path / "rdd")
    write_xml(
        rdd / "Czech" / "train" / "annotations" / "xmls" / "Czech_000000.xml",
        64,
        48,
        [("D99", 1, 1, 9, 9)],
    )
    res = model_a_data.build(rdd, svrdd_tree(tmp_path / "SVRDD_YOLO"), tmp_path / "out", cfg)
    assert res.unknown_codes == ["D99"] and res.all.dropped_classes.get("D99") == 1
    assert "D99" not in cfg.taxonomy.rdd2022
