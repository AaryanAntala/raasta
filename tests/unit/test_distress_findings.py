"""Pavement-distress findings (S13), the wide-box filter on signs, and the junction rule that leaves out cross roads."""

from __future__ import annotations

import pandas as pd
import pytest

from raasta.core.config import Config, default_config_dir, load_config
from raasta.rules.distress import distress_findings
from raasta.stages.s03_detect import drop_wide_boxes


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


def _obs(rows: list[tuple]) -> pd.DataFrame:
    cols = [
        "obs_id",
        "class_name",
        "chainage_m",
        "extent_m2",
        "extent_lo_m2",
        "extent_hi_m2",
        "n_views",
        "best_image_id",
        "mean_score",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["kind"] = "distress"
    return df


SEGMENTS = pd.DataFrame({
    "segment_id": ["s0", "s1", "s2", "s3"], "ch_start_m": [0.0, 100.0, 200.0, 300.0],
    "ch_end_m": [100.0, 200.0, 300.0, 400.0], "assessable": [True, True, True, False],
})  # fmt: skip


def _distress(cracking: list[float], potholes: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "segment_id": ["s0", "s1", "s2", "s3"], "cracking_pct": cracking, "potholes_pct": potholes,
        "band": ["Good", "Fair", "Poor", None],
    })  # fmt: skip


def test_cracking_severity_follows_the_irc82_bands(cfg: Config) -> None:
    obs = _obs([
        ("o0", "alligator_crack", 50.0, 3.0, 2.0, 4.0, 1, "img0", 0.8),   # 3 % of the segment: below Fair -> advisory
        ("o1", "alligator_crack", 150.0, 7.0, 6.0, 8.0, 1, "img1", 0.7),  # 7 %: Fair -> major
        ("o2", "longitudinal_crack", 250.0, 12.0, 10.0, 14.0, 1, "img2", 0.9),  # 12 %: Poor -> critical
        ("o3", "longitudinal_crack", 260.0, None, None, None, 1, "img3", 0.6),  # seen, not measurable
    ])  # fmt: skip
    rows = distress_findings(obs, _distress([3.0, 7.0, 12.0, 0.0], [0.0] * 4), SEGMENTS, cfg)
    by_seg = {round(r["chainage_m"]): r for r in rows}
    assert [by_seg[50]["criticality"], by_seg[150]["criticality"], by_seg[250]["criticality"]] == [
        "advisory",
        "major",
        "critical",
    ]
    assert all(r["finding_type"] == "distress" and r["asset_type"] == "pavement" for r in rows)
    assert "too far away to measure" in by_seg[250]["detail"]
    assert by_seg[250]["evidence_image_ids"][0] == "img2"  # the largest crack first


def test_below_the_floor_and_unrated_segments_give_no_cracking_finding(cfg: Config) -> None:
    obs = _obs(
        [
            ("o0", "alligator_crack", 50.0, 0.5, 0.4, 0.6, 1, "i", 0.8),
            ("o1", "alligator_crack", 350.0, 9.0, 8.0, 10.0, 1, "i", 0.8),
        ]
    )
    assert (
        distress_findings(obs, _distress([0.5, 0.0, 0.0, float("nan")], [0.0] * 4), SEGMENTS, cfg)
        == []
    )


def test_every_pothole_is_listed_even_in_an_unrated_segment(cfg: Config) -> None:
    obs = _obs([
        ("p0", "pothole", 20.0, 0.2, 0.1, 0.3, 2, "i0", 0.7),
        ("p1", "pothole", 350.0, None, None, None, 1, "i1", 0.5),  # segment s3 is not assessable
    ])  # fmt: skip
    rows = distress_findings(
        obs, _distress([0.0] * 3 + [float("nan")], [0.05, 0.0, 0.0, float("nan")]), SEGMENTS, cfg
    )
    assert [r["criticality"] for r in rows] == ["major", "major"]
    assert "size not measurable" in rows[1]["detail"]
    poor = distress_findings(obs.head(1), _distress([0.0] * 4, [1.5, 0.0, 0.0, 0.0]), SEGMENTS, cfg)
    assert poor[0]["criticality"] == "critical" and poor[0]["rule_status"] == "verified"


def test_wide_sign_boxes_are_dropped_but_other_classes_are_not() -> None:
    det = pd.DataFrame({
        "model": ["B"] * 3, "class_name": ["traffic_sign", "traffic_sign", "marking_faded"],
        "x1": [0, 0, 0], "x2": [20, 60, 100], "y1": [0, 0, 0], "y2": [20, 20, 10],
    })  # fmt: skip
    assert list(drop_wide_boxes(det, {"B": {"traffic_sign": 2.0}}).index) == [0, 2]


def test_junction_rule_skips_cross_roads_only(cfg: Config) -> None:
    from raasta.rules.expr import safe_eval

    rule = next(r for r in cfg.rules.rules if r.id == "JUNCTION_SIGN")
    where = rule.trigger.where
    assert where is not None
    assert [
        bool(safe_eval(where, {"junction_type": t}))
        for t in ("side_road", "t_junction", "cross_road")
    ] == [True, True, False]


def test_blind_classes_never_become_findings(cfg: Config) -> None:
    obs = _obs(
        [
            ("p0", "pothole", 20.0, 16.0, 9.0, 30.0, 1, "i0", 0.7),
            ("c0", "alligator_crack", 150.0, 7.0, 6.0, 8.0, 1, "i1", 0.7),
        ]
    )
    blind = frozenset({"pothole", "alligator_crack"})
    assert (
        distress_findings(obs, _distress([0.0, 7.0, 0.0, 0.0], [0.0] * 4), SEGMENTS, cfg, blind)
        == []
    )
