"""Tests for S09 drainage (D6) and S11 geometry features (D7)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from raasta import fixture as fx
from raasta.core import geo
from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.contracts import CRS_WGS84
from raasta.core.run import RunManager
from raasta.stages import build_registry
from raasta.stages.s09_drainage import MIN_IMAGES, build_drainage
from raasta.stages.s11_geometry import build_features, detect_curves

FIX = fx.default_fixture_dir()


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def truth() -> dict:  # type: ignore[type-arg]
    return json.loads((FIX / "truth.json").read_text())


@pytest.fixture(scope="module")
def run(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    m = RunManager(tmp_path_factory.mktemp("data"), build_registry(), cfg, "synthetic")
    m.execute()
    return m.run_dir


def centreline_from_layout(
    layout: tuple[fx.Piece, ...], *, noise: float = 0.0, **cols: object
) -> gpd.GeoDataFrame:
    crs = geo.metric_crs(*fx.ORIGIN_LONLAT)
    x0, y0 = geo.lonlat_to_xy(crs, *fx.ORIGIN_LONLAT)
    xy = fx.build_path_xy(float(x0), float(y0), layout)
    if noise:
        xy = xy + np.random.default_rng(5).normal(0, noise, xy.shape)
    lon, lat = geo.xy_to_lonlat(crs, xy[:, 0], xy[:, 1])
    row = {
        "corridor_id": "t",
        "length_m": 0.0,
        "osm_way_ids": [1],
        "carriageway_width_m": 7.0,
        "lanes": 2,
        "maxspeed_kmh": 100.0,
        "highway_class": "primary",
        **cols,
    }
    return gpd.GeoDataFrame(
        [row], geometry=[LineString(np.column_stack([lon, lat]))], crs=CRS_WGS84
    )


def metric_line(gdf: gpd.GeoDataFrame) -> LineString:
    lon, lat = np.asarray(gdf.geometry.iloc[0].coords).T
    crs = geo.metric_crs(float(lon[0]), float(lat[0]))
    x, y = geo.lonlat_to_xy(crs, lon, lat)
    return LineString(np.column_stack([x, y]))


# =============================== D6: drainage ==================================================
def test_fixture_drainage_matches_truth(run: Path, truth: dict) -> None:  # type: ignore[type-arg]
    out = read_artefact("segment_drainage", run / "S09_drainage").set_index(["segment_id", "side"])
    checked = 0
    for r in truth["expected_drainage"]:
        row = out.loc[(f"seg_{int(r['ch_start_m']):05d}", r["side"])]
        if r["segment_index"] == 11:
            assert row["state"] == "not_visible"
        else:
            assert row["state"] == r["expected_state"], r
            # camera chainage differs from the nominal position by a few cm on curves, so a
            # boundary image can fall in the neighbouring segment
            assert row["confidence"] >= 0.9
        checked += 1
    assert checked == 44 and len(out) == 44


def _crops(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "det_id": None,
                "image_id": i,
                "side": "L",
                "classifier": "E",
                "label": lab,
                "score": sc,
            }
            for i, lab, sc in rows
        ]
    )


def _qc(n: int, start: float = 0.0, step: float = 5.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": [f"i{k}" for k in range(n)],
            "keep": True,
            "chainage_m": [start + k * step for k in range(n)],
        }
    )


def _segs() -> pd.DataFrame:
    return pd.DataFrame(
        {"segment_id": ["s0", "s1"], "ch_start_m": [0.0, 100.0], "ch_end_m": [100.0, 200.0]}
    )


def test_weighted_majority_and_confidence(cfg: Config) -> None:
    crops = _crops(
        [
            ("i0", "drain_blocked", 0.9),
            ("i1", "drain_clear", 0.4),
            ("i2", "drain_blocked", 0.8),
            ("i3", "drain_clear", 0.3),
        ]
    )
    out = build_drainage(crops, _qc(4), _segs(), cfg).set_index(["segment_id", "side"])
    row = out.loc[("s0", "L")]
    assert row["state"] == "drain_blocked" and row["n_images"] == 4
    assert row["confidence"] == pytest.approx(1.7 / 2.4)
    assert row["df_hdm4"] == cfg.forecast.drainage_df["drain_blocked"].value


def test_fewer_than_three_images_is_not_visible(cfg: Config) -> None:
    assert MIN_IMAGES == 3
    crops = _crops([("i0", "drain_blocked", 0.9), ("i1", "drain_blocked", 0.9)])
    out = build_drainage(crops, _qc(2), _segs(), cfg).set_index(["segment_id", "side"])
    assert (
        out.loc[("s0", "L"), "state"] == "not_visible" and out.loc[("s0", "L"), "confidence"] == 0.0
    )
    assert out.loc[("s0", "L"), "df_hdm4"] == cfg.forecast.drainage_df["not_visible"].value
    assert out.loc[("s1", "L"), "n_images"] == 0  # no images at all
    assert out.loc[("s0", "R"), "state"] == "not_visible"  # no right-side labels


def test_images_not_kept_are_ignored(cfg: Config) -> None:
    crops = _crops([(f"i{k}", "drain_blocked", 0.9) for k in range(4)])
    qc = _qc(4)
    qc["keep"] = False
    out = build_drainage(crops, qc, _segs(), cfg).set_index(["segment_id", "side"])
    assert out.loc[("s0", "L"), "state"] == "not_visible"


def test_segment_boundary_assignment(cfg: Config) -> None:
    crops = _crops([(f"i{k}", "drain_clear", 0.9) for k in range(6)])
    qc = _qc(6, start=97.5, step=1.0)  # 97.5 .. 102.5 straddles the 100 m boundary
    out = build_drainage(crops, qc, _segs(), cfg).set_index(["segment_id", "side"])
    assert out.loc[("s0", "L"), "n_images"] == 3 and out.loc[("s1", "L"), "n_images"] == 3


# =============================== D7: geometry features =========================================
def test_curves_match_truth(run: Path, truth: dict) -> None:  # type: ignore[type-arg]
    gf = read_artefact("geometry_features", run / "S11_geometry")
    curves = gf[gf["type"] == "curve"].set_index("feature_id")
    assert len(curves) == 5
    for c in truth["curves"]:
        row = curves.loc[c["id"]]
        attrs = json.loads(row["attrs"])
        assert row["ch_start_m"] == pytest.approx(c["ch_start_m"], abs=5.0), c["id"]
        assert row["ch_end_m"] == pytest.approx(c["ch_end_m"], abs=5.0), c["id"]
        assert attrs["radius_m"] == pytest.approx(c["radius_m"], rel=0.05), c["id"]
        assert attrs["direction"] == c["direction"]
        assert attrs["v_safe_kmh"] == pytest.approx(c["v_safe_kmh"], rel=0.03)
        assert attrs["warrants_curve_sign"] == c["warrants_curve_sign"], c["id"]


def test_reverse_bends_match_truth(run: Path, truth: dict) -> None:  # type: ignore[type-arg]
    gf = read_artefact("geometry_features", run / "S11_geometry")
    rb = gf[gf["type"] == "reverse_bend"]
    expected = [r for r in truth["reverse_bends"] if r["warrants_reverse_bend_sign"]]
    assert len(rb) == len(expected) == 1
    attrs = json.loads(rb["attrs"].iloc[0])
    assert attrs["curves"] == ["curve_1", "curve_2"] and attrs["tangent_m"] == pytest.approx(
        110.0, abs=1.0
    )
    assert rb["ch_start_m"].iloc[0] == pytest.approx(400.0, abs=5.0) and rb["ch_end_m"].iloc[
        0
    ] == pytest.approx(740.0, abs=5.0)


def test_point_features_from_osm(run: Path) -> None:
    gf = read_artefact("geometry_features", run / "S11_geometry").set_index("feature_id")
    assert gf.loc["junction_1", "ch_start_m"] == pytest.approx(1300.0, abs=1.0)
    assert json.loads(gf.loc["junction_1", "attrs"])["junction_type"] == "t_junction"
    assert gf.loc["school_1", "side"] == "L" and gf.loc["school_1", "ch_start_m"] == pytest.approx(
        1500.0, abs=1.0
    )
    assert gf.loc["bridge_1", "ch_start_m"] == 1700.0 and gf.loc["bridge_1", "ch_end_m"] == 1750.0
    assert set(gf["type"]) == {"curve", "reverse_bend", "junction", "school", "bridge"}
    assert gf.crs.to_epsg() == 4326


def test_straight_corridor_has_no_curves(cfg: Config) -> None:
    gdf = centreline_from_layout((fx.Piece("straight", 500),))
    assert detect_curves(metric_line(gdf), cfg) == []
    assert len(build_features(gdf, None, cfg)) == 0


def test_single_right_and_left_curves(cfg: Config) -> None:
    for kind, direction in (("right", "right"), ("left", "left")):
        gdf = centreline_from_layout(
            (fx.Piece("straight", 200), fx.Piece(kind, 100, 100), fx.Piece("straight", 200))
        )  # type: ignore[arg-type]
        (c,) = detect_curves(metric_line(gdf), cfg)
        assert c["direction"] == direction
        assert c["radius_m"] == pytest.approx(100.0, rel=0.05)
        assert c["ch_start_m"] == pytest.approx(200.0, abs=5.0) and c["ch_end_m"] == pytest.approx(
            300.0, abs=5.0
        )
        assert c["deflection_deg"] == pytest.approx(math.degrees(1.0), rel=0.1)


def test_small_noise_does_not_create_or_lose_curves(cfg: Config, truth: dict) -> None:  # type: ignore[type-arg]
    """2 cm vertex noise: still five curves with the right directions; endpoints drift by tens of
    metres and radii by about 20% (real OSM geometry will need smoothing first, task B1)."""
    gdf = centreline_from_layout(fx.LAYOUT, noise=0.02)
    curves = detect_curves(metric_line(gdf), cfg)
    assert [c["direction"] for c in curves] == ["right", "left", "right", "right", "left"]
    for found, exp in zip(curves, truth["curves"], strict=True):
        assert found["radius_m"] == pytest.approx(exp["radius_m"], rel=0.25)
        assert found["ch_start_m"] == pytest.approx(exp["ch_start_m"], abs=40.0)
        assert found["ch_end_m"] == pytest.approx(exp["ch_end_m"], abs=40.0)


def test_tiny_bend_is_ignored(cfg: Config) -> None:
    gdf = centreline_from_layout(
        (fx.Piece("straight", 200), fx.Piece("right", 10, 800), fx.Piece("straight", 200))
    )
    assert detect_curves(metric_line(gdf), cfg) == []


def test_missing_maxspeed_uses_design_speed(cfg: Config) -> None:
    gdf = centreline_from_layout(
        (fx.Piece("straight", 100), fx.Piece("right", 100, 100), fx.Piece("straight", 100)),
        maxspeed_kmh=None,
        highway_class="secondary",
    )
    gf = build_features(gdf, None, cfg)
    attrs = json.loads(gf[gf["type"] == "curve"]["attrs"].iloc[0])
    assert attrs["v_app_kmh"] == cfg.pipeline.geometry.design_speed_kmh["secondary"].value


def test_osm_buffers_drop_far_features(cfg: Config) -> None:
    gdf = centreline_from_layout((fx.Piece("straight", 1000),))
    line = metric_line(gdf)
    crs = geo.metric_crs(*fx.ORIGIN_LONLAT)

    def at(ch: float, off: float) -> list[float]:
        p = geo.point_at(line, ch, off)
        lo, la = geo.xy_to_lonlat(crs, p.x, p.y)
        return [float(lo), float(la)]

    osm = {
        "way": {"id": 1},
        "features": [
            {"type": "school", "lonlat": at(300, -30)},  # within 50 m: kept
            {"type": "school", "lonlat": at(600, -80)},  # beyond 50 m: dropped
            {"type": "water", "lonlat": at(400, 5)},  # within the clear zone: kept
            {"type": "water", "lonlat": at(700, 60)},  # far: dropped
        ],
    }
    gf = build_features(gdf, osm, cfg)
    assert sorted(gf["type"]) == ["school", "water"]
    assert gf["feature_id"].is_unique


def test_features_are_deterministic(cfg: Config) -> None:
    gdf = read_artefact("centreline", FIX)
    osm = json.loads((FIX / "osm_features.json").read_text())
    a = build_features(gdf, osm, cfg)  # type: ignore[arg-type]
    b = build_features(gdf, osm, cfg)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(
        pd.DataFrame(a.drop(columns="geometry")), pd.DataFrame(b.drop(columns="geometry"))
    )
