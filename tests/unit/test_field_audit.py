"""The field audit tools: Wilson interval, per-class precision, frame-level recall, sampling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from raasta.eval.audit import frame_summary, pick, summarise, wilson, write_summary


def test_wilson_interval() -> None:
    lo, hi = wilson(12, 16)
    assert 0.5 < lo < 0.75 < hi < 0.92
    assert wilson(0, 0)[0] != wilson(0, 0)[0]  # nan
    assert wilson(10, 10)[1] == 1.0 and wilson(0, 10)[0] == 0.0


def test_pick_is_stratified_and_reproducible() -> None:
    d = pd.DataFrame({"class_name": ["a"] * 30 + ["b"] * 3, "det_id": range(33)})
    p1, p2 = pick(d, 16, 0), pick(d, 16, 0)
    assert p1["det_id"].tolist() == p2["det_id"].tolist()
    assert (p1["class_name"] == "a").sum() == 16 and (p1["class_name"] == "b").sum() == 3


def _csv(tmp_path: Path, verdicts: list[str], cls: str = "pothole") -> Path:
    path = tmp_path / "a.csv"
    pd.DataFrame({"class_name": [cls] * len(verdicts), "verdict": verdicts}).to_csv(
        path, index=False
    )
    return path


def test_summarise_counts_and_refuses_blanks(tmp_path: Path) -> None:
    s = summarise(
        _csv(tmp_path, ["tp"] * 6 + ["fp"] * 2 + ["unsure"]), corridor="c", run_id="r", reviewer="x"
    )
    v = s["per_class"]["pothole"]
    assert (v["tp"], v["fp"], v["unsure"]) == (6, 2, 1) and v["precision"] == 0.75
    with pytest.raises(ValueError, match="no verdict"):
        summarise(_csv(tmp_path, ["tp", ""]), corridor="c", run_id="r", reviewer="x")
    with pytest.raises(ValueError, match="unknown verdicts"):
        summarise(_csv(tmp_path, ["yes"]), corridor="c", run_id="r", reviewer="x")
    write_summary(s, tmp_path)
    assert (tmp_path / "field_audit.json").exists()


def test_frame_recall(tmp_path: Path) -> None:
    path = _csv(tmp_path, ["ok", "ok", "partial", "missed", "clean", "fp_only"])
    s = frame_summary(path, corridor="c", run_id="r", reviewer="x")
    assert s["frames_with_visible_distress"] == 4
    assert s["found_some"]["share"] == 0.75 and s["found_all"]["share"] == 0.5
    none = frame_summary(_csv(tmp_path, ["clean", "clean"]), corridor="c", run_id="r", reviewer="x")
    assert none["found_some"]["share"] is None


def test_mapillary_polygons_become_yolo_boxes() -> None:
    import base64

    mvt = pytest.importorskip(
        "mapbox_vector_tile"
    )  # an optional (ml) dependency: not installed in CI

    from raasta.training.convert.mapillary_distill import (
        keep_box,
        polygon_boxes,
        split_by_area,
        yolo_lines,
    )

    ring = [[1024, 2048], [3072, 2048], [3072, 2560], [1024, 2560], [1024, 2048]]
    tile = mvt.encode(
        [
            {
                "name": "mpy-or",
                "features": [
                    {"geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {}}
                ],
            }
        ],
        default_options={"y_coord_down": True},
    )
    (box,) = polygon_boxes(base64.b64encode(tile).decode())
    assert box == pytest.approx((0.25, 0.5, 0.75, 0.625), abs=1e-3)
    assert keep_box(box) and not keep_box((0.1, 0.1, 0.105, 0.5))
    line = yolo_lines([("drain", box)])[0].split()
    assert line[0] == "1" and float(line[1]) == pytest.approx(0.5, abs=1e-3)
    val = split_by_area(["a", "a", "b", "c", "d", "e"], 0.2)
    assert len(val) == 1


def test_change_between_surveys_needs_non_overlapping_ranges() -> None:
    from raasta.reporting.change import _range_change, compare

    assert _range_change(1.0, 2.0, 2.5, 4.0) == "worse"
    assert _range_change(3.0, 4.0, 1.0, 2.0) == "better"
    assert _range_change(1.0, 3.0, 2.0, 4.0) == "no_clear_change"
    assert _range_change(1.0, 3.0, float("nan"), 4.0) == "not_comparable"

    class Stub:
        def __init__(self, cid: str, when: str, crack: float, x0: float) -> None:
            self.cid, self.when, self.crack, self.x0 = cid, when, crack, x0

        def corridor(self) -> dict:  # type: ignore[type-arg]
            return {"id": self.cid, "imagery": {"first_capture": self.when}}

        def segment_table(self) -> pd.DataFrame:
            c = self.crack
            return pd.DataFrame([{"segment_id": "s0", "ch_start_m": 0.0, "band": "Good", "rating_irc_norm": 3.0,
                                  "rating_lo": 2.9, "rating_hi": 3.0, "cracking_pct": c, "cracking_lo": c - 0.5,
                                  "cracking_hi": c + 0.5, "potholes_pct": 0.0, "potholes_lo": 0.0, "potholes_hi": 0.0}])  # fmt: skip

        def segments_geojson(self) -> dict:  # type: ignore[type-arg]
            line = [[self.x0, 28.0], [self.x0 + 0.001, 28.0]]
            return {"features": [{"geometry": {"type": "LineString", "coordinates": line}}]}

        def findings(self) -> list:  # type: ignore[type-arg]
            return []

    out = compare(Stub("a", "2025-01-01", 1.0, 77.0), Stub("b", "2026-01-01", 4.0, 77.0001))
    assert (
        out["summary"]["segments_compared"] == 1
        and out["segments"][0]["cracking_change"] == "worse"
    )
    far = compare(Stub("a", "2025-01-01", 1.0, 77.0), Stub("b", "2026-01-01", 1.0, 77.5))
    assert far["summary"]["segments_compared"] == 0


def test_night_sign_brightness_and_lighting_mode() -> None:
    import numpy as np

    from raasta.core.config import default_config_dir, load_config
    from raasta.models.registry import blind_classes
    from raasta.night import sign_brightness

    g = np.full((200, 300), 20, np.uint8)
    g[80:120, 120:170] = 230  # a lit sign on a dark scene
    m = sign_brightness(g, (120, 80, 170, 120))
    assert m is not None and m["contrast_ratio"] > 8 and m["saturated_share"] == 0.0
    assert sign_brightness(g, (0, 0, 10, 10)) is None  # too small to measure
    cfg = load_config(default_config_dir())
    night = blind_classes(cfg, "video_gpx", "night")
    assert (
        set(cfg.taxonomy.model_a.classes) <= night
    )  # no pavement parameter is assessed in the dark
    assert {"crash_barrier", "delineator", "marking_faded"} <= night and "traffic_sign" not in night
    assert "pothole" not in blind_classes(cfg, "video_gpx", "day")


def test_review_page_lists_every_box(tmp_path: Path) -> None:
    from raasta.eval.audit import write_review_page

    rows = [
        {
            "audit_id": f"a_{k}",
            "sheet": "a.jpg",
            "cell": k,
            "class_name": "a",
            "verdict": "",
            "note": "",
        }
        for k in range(3)
    ]
    page = write_review_page(tmp_path, rows)
    html = page.read_text()
    assert '"audit_id": "a_2"' in html and "Download audit.csv" in html


def test_dark_footage_is_recognised_as_night(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    from raasta.core.config import default_config_dir, load_config
    from raasta.video_corridor import looks_like_night

    cfg = load_config(default_config_dir())
    dark, bright = [], []
    for k in range(6):
        for kind, level, out in (("d", 25, dark), ("b", 150, bright)):
            p = tmp_path / f"{kind}{k}.jpg"
            cv2.imwrite(str(p), np.full((120, 160, 3), level, np.uint8))
            out.append(p)
    assert looks_like_night(dark, "2026-03-17T04:13:15+00:00", cfg)  # dark frames at 09:43 local
    assert not looks_like_night(bright, "2026-03-17T04:13:15+00:00", cfg)
    assert looks_like_night(
        bright, "2026-03-17T15:00:00+00:00", cfg
    )  # 20:30 local: outside daylight hours


def test_findings_audit_counts_each_kind_of_mistake(tmp_path: Path) -> None:
    from raasta.eval.audit import findings_summary

    rows = (
        [("missing", "critical", "CURVE_WARNING_SIGN", "absent")] * 3
        + [("missing", "critical", "CURVE_WARNING_SIGN", "there")]  # the detector missed it
        + [("missing", "advisory", "JUNCTION_SIGN", "not_required")] * 2
        + [("missing", "advisory", "JUNCTION_SIGN", "unsure")]
        + [("present_ok", "advisory", "JUNCTION_SIGN", "there")] * 2
        + [("present_ok", "advisory", "JUNCTION_SIGN", "absent")]
    )
    path = tmp_path / "f.csv"
    pd.DataFrame(rows, columns=["raasta_says", "criticality", "rule_id", "verdict"]).to_csv(
        path, index=False
    )
    s = findings_summary(path, corridor="c", run_id="r", reviewer="x")
    g = s["gap_findings"]
    assert (g["judged"], g["right"], g["unsure"]) == (7, 3, 1) and g["share_right"] == 0.5
    assert s["by_criticality"]["critical"]["counts"] == {"absent": 3, "there": 1}
    assert s["by_rule"]["JUNCTION_SIGN"]["counts"]["not_required"] == 2
    assert s["present_results"]["share_right"] == round(2 / 3, 3)
    with pytest.raises(ValueError, match="every finding needs a verdict"):
        pd.DataFrame(
            [("missing", "critical", "R", "")],
            columns=["raasta_says", "criticality", "rule_id", "verdict"],
        ).to_csv(path, index=False)
        findings_summary(path, corridor="c", run_id="r", reviewer="x")
