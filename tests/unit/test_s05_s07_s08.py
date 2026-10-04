"""Tests for S05 observations (D3), S07 segments (D4) and S08 IRC:82 health (D5)."""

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
from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.stages import build_registry
from raasta.stages.s05_observations import build_observations
from raasta.stages.s07_segments import build_segments
from raasta.stages.s08_health import band_of, param_rating, rate_segment

FIX = fx.default_fixture_dir()


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def truth() -> dict:  # type: ignore[type-arg]
    return json.loads((FIX / "truth.json").read_text())


@pytest.fixture(scope="module")
def run(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = tmp_path_factory.mktemp("data")
    m = RunManager(data, build_registry(), cfg, "synthetic")
    m.execute()
    return m.run_dir


def art(run: Path, stage: str, name: str) -> pd.DataFrame:
    return read_artefact(name, run / stage)


# =============================== D3: observations ==============================================
def test_observations_match_truth_objects(run: Path, truth: dict) -> None:  # type: ignore[type-arg]
    obs = art(run, "S05_observations", "observations")
    objs = truth["objects"]
    assert len(obs) == len(objs) == 47
    assert (
        obs["class_name"].value_counts().to_dict()
        == pd.Series([o["class_name"] for o in objs]).value_counts().to_dict()
    )
    for o in objs:
        same = obs[obs["class_name"] == o["class_name"]]
        signed = same["offset_m"] * same["side"].map({"R": 1.0, "L": -1.0, "C": 0.0})
        err = np.hypot(same["chainage_m"] - o["chainage_m"], signed - o["offset_m"])
        assert err.min() < 0.1, o["id"]
        row = same.loc[err.idxmin()]
        assert row["n_views"] == o["n_views"], o["id"]
        if o["kind"] == "ground":
            assert row["extent_m2"] == pytest.approx(o["extent_m2"], rel=0.02), o["id"]
            assert row["along_m"] == pytest.approx(o["along_m"], rel=0.02)
        else:
            assert pd.isna(row["extent_m2"]) and pd.isna(row["along_m"])


def test_pothole_seen_in_many_images_is_one_observation(run: Path) -> None:
    obs = art(run, "S05_observations", "observations")
    assert (obs["class_name"] == "pothole").sum() == 5
    assert obs.loc[obs["class_name"] == "pothole", "n_views"].min() >= 3


def test_labels_from_votes(run: Path) -> None:
    obs = art(run, "S05_observations", "observations").set_index("obs_id")
    signs = obs[obs["class_name"] == "traffic_sign"]
    by_chainage = {round(r.chainage_m): (r.sign_type, r.condition) for r in signs.itertuples()}
    assert by_chainage[190] == ("curve_right", "ok")
    assert by_chainage[1290] == ("school_ahead", "faded")
    barriers = obs[obs["class_name"] == "crash_barrier"]
    left = barriers[barriers["side"] == "L"]
    right = barriers[barriers["side"] == "R"]
    assert (left["condition"] == "damaged").all() and (right["condition"] == "ok").all()
    assert barriers["sign_type"].isna().all()
    assert obs[obs["class_name"] == "pothole"]["condition"].isna().all()


def test_far_only_object_is_kept_without_extent(cfg: Config) -> None:
    """A cluster with no valid view still exists (existence only) but carries no extent."""
    proj = pd.DataFrame(
        {
            "det_id": ["a", "b"],
            "ground_x_m": [1.0, 1.0],
            "ground_z_m": [25.0, 24.0],
            "lon": [77.0, 77.0],
            "lat": [28.0, 28.0],
            "chainage_m": [100.0, 100.2],
            "offset_m": [1.0, 1.0],
            "side": ["R", "R"],
            "extent_m2": [0.5, 0.52],
            "extent_lo_m2": [0.4, 0.4],
            "extent_hi_m2": [0.6, 0.6],
            "along_m": [1.0, 1.0],
            "across_m": [0.5, 0.5],
            "range_m": [22.0, 21.0],
            "valid": [False, False],
            "reason": ["too_far", "too_far"],
            "calibration_ratio": [np.nan, np.nan],
        }
    )
    det = pd.DataFrame(
        {
            "det_id": ["a", "b"],
            "image_id": ["i1", "i2"],
            "class_name": ["pothole"] * 2,
            "model": ["A"] * 2,
            "score": [0.6, 0.62],
        }
    )
    crops = pd.DataFrame(columns=["det_id", "image_id", "side", "classifier", "label", "score"])
    obs = build_observations(proj, det, crops, cfg)
    assert len(obs) == 1
    assert pd.isna(obs["extent_m2"].iloc[0]) and obs["n_views"].iloc[0] == 2


def _two_potholes(dist_m: float, cfg: Config) -> int:
    def row(i: int, ch: float) -> dict[str, object]:
        return {
            "det_id": f"d{i}",
            "ground_x_m": 0.0,
            "ground_z_m": 8.0,
            "lon": 77.0,
            "lat": 28.0,
            "chainage_m": ch,
            "offset_m": 0.5,
            "side": "R",
            "extent_m2": 0.2,
            "extent_lo_m2": 0.15,
            "extent_hi_m2": 0.25,
            "along_m": 0.6,
            "across_m": 0.5,
            "range_m": 8.0,
            "valid": True,
            "reason": None,
            "calibration_ratio": np.nan,
        }

    proj = pd.DataFrame([row(1, 100.0), row(2, 100.0 + dist_m)])
    det = pd.DataFrame(
        {
            "det_id": ["d1", "d2"],
            "image_id": ["i1", "i2"],
            "class_name": ["pothole"] * 2,
            "model": ["A"] * 2,
            "score": [0.9, 0.9],
        }
    )
    crops = pd.DataFrame(columns=["det_id", "image_id", "side", "classifier", "label", "score"])
    return len(build_observations(proj, det, crops, cfg))


def test_close_objects_merge_and_distant_ones_stay_separate(cfg: Config) -> None:
    eps = cfg.pipeline.dedup.distress_eps_m
    assert _two_potholes(1.0, cfg) == 1  # documented behaviour: closer than eps merges
    assert _two_potholes(eps + 3.0, cfg) == 2


def test_weighted_vote_and_empty_input(cfg: Config) -> None:
    proj = pd.DataFrame(
        {
            "det_id": ["a", "b", "c"],
            "ground_x_m": [0.0] * 3,
            "ground_z_m": [8.0] * 3,
            "lon": [77.0] * 3,
            "lat": [28.0] * 3,
            "chainage_m": [50.0, 50.1, 50.2],
            "offset_m": [4.5] * 3,
            "side": ["L"] * 3,
            "extent_m2": [np.nan] * 3,
            "extent_lo_m2": [np.nan] * 3,
            "extent_hi_m2": [np.nan] * 3,
            "along_m": [np.nan] * 3,
            "across_m": [np.nan] * 3,
            "range_m": [8.0] * 3,
            "valid": [True] * 3,
            "reason": [None] * 3,
            "calibration_ratio": [np.nan] * 3,
        }
    )
    det = pd.DataFrame(
        {
            "det_id": ["a", "b", "c"],
            "image_id": ["i1", "i2", "i3"],
            "class_name": ["traffic_sign"] * 3,
            "model": ["B"] * 3,
            "score": [0.9, 0.9, 0.9],
        }
    )
    crops = pd.DataFrame(
        [
            {
                "det_id": "a",
                "image_id": "i1",
                "side": None,
                "classifier": "C",
                "label": "speed_limit",
                "score": 0.9,
            },
            {
                "det_id": "b",
                "image_id": "i2",
                "side": None,
                "classifier": "C",
                "label": "speed_limit",
                "score": 0.8,
            },
            {
                "det_id": "c",
                "image_id": "i3",
                "side": None,
                "classifier": "C",
                "label": "curve_left",
                "score": 0.95,
            },
            {
                "det_id": "a",
                "image_id": "i1",
                "side": None,
                "classifier": "D",
                "label": "faded",
                "score": 0.7,
            },
        ]
    )
    obs = build_observations(proj, det, crops, cfg)
    assert obs["sign_type"].iloc[0] == "speed_limit"  # 1.7 vs 0.95
    assert obs["condition"].iloc[0] == "faded"
    empty = build_observations(proj.iloc[0:0], det, crops, cfg)
    assert len(empty) == 0


def test_observation_ids_are_deterministic(run: Path) -> None:
    obs = art(run, "S05_observations", "observations")
    assert obs["obs_id"].tolist() == [f"obs_{i:05d}" for i in range(len(obs))]
    assert obs["chainage_m"].is_monotonic_increasing


# =============================== D4: segments ==================================================
def test_segments_and_coverage(run: Path) -> None:
    seg = art(run, "S07_segments", "segments")
    assert len(seg) == 22
    assert seg["segment_id"].iloc[0] == "seg_00000" and seg["segment_id"].iloc[11] == "seg_01100"
    assert np.allclose(seg["area_m2"].iloc[:21], 700.0, atol=0.1)
    blind = seg[~seg["assessable"]]
    assert blind["segment_id"].tolist() == ["seg_01100"]
    assert blind["coverage_frac"].iloc[0] == pytest.approx(0.2, abs=0.02)
    full = seg[seg["assessable"]]
    assert (full["coverage_frac"] >= 0.95).all()
    assert (seg["imaged_area_m2"] <= seg["area_m2"] + 1e-9).all()


def test_segment_geometry(run: Path) -> None:
    seg = art(run, "S07_segments", "segments")
    assert isinstance(seg, gpd.GeoDataFrame) and seg.crs.to_epsg() == 4326
    assert seg.geometry.geom_type.eq("LineString").all()
    assert seg["ch_end_m"].iloc[0] - seg["ch_start_m"].iloc[0] == 100.0
    assert seg["ch_end_m"].iloc[-1] == pytest.approx(2200.0, abs=0.05)


def test_single_image_gives_tiny_coverage(cfg: Config) -> None:
    centre = read_artefact("centreline", FIX)
    images = read_artefact("images", FIX).iloc[[100]]
    qc = read_artefact("images_qc", FIX)
    seg = build_segments(centre, images, qc, cfg)  # type: ignore[arg-type]
    assert seg["coverage_frac"].max() < 0.2
    assert not seg["assessable"].any()


def test_images_not_kept_are_ignored(cfg: Config) -> None:
    centre = read_artefact("centreline", FIX)
    images = read_artefact("images", FIX)
    qc = read_artefact("images_qc", FIX).copy()
    qc["keep"] = False
    seg = build_segments(centre, images, qc, cfg)  # type: ignore[arg-type]
    assert (seg["coverage_frac"] == 0).all()


# =============================== D5: IRC:82 health =============================================
def test_param_rating_irc_example_rows() -> None:
    """IRC:82-2015 Appendix-4 worked example, highways (Table 5.1)."""
    assert param_rating(9.00, 10, 5) == 1.2  # cracking
    assert param_rating(8.00, 10, 1) == 1.2  # ravelling
    assert param_rating(0.00, 1, 0.1) == 3.0  # potholes
    assert param_rating(0.09, 1, 0.1) == 2.1  # shoving
    assert param_rating(5.00, 10, 1) == 1.5  # patching
    assert param_rating(4.00, 5, 1) == 1.2  # settlement
    # The rut-depth row prints 1.3 in the code; this formula gives 1.2 (documented discrepancy).
    assert param_rating(9.0, 10, 5) == 1.2


def test_param_rating_boundaries() -> None:
    assert param_rating(10.0001, 10, 5) == 1.0 and param_rating(10, 10, 5) == 1.0
    assert param_rating(5.0, 10, 5) == 2.0
    assert param_rating(4.999, 10, 5) == 2.0  # just below the good threshold, truncated
    assert param_rating(0.0, 10, 5) == 3.0
    assert param_rating(-1.0, 10, 5) == 3.0  # negative clipped to zero
    assert param_rating(1e6, 10, 5) == 1.0


def test_rate_segment_published_example_gives_fair(cfg: Config) -> None:
    q = {
        "cracking": 9,
        "ravelling": 8,
        "potholes": 0,
        "shoving": 0.09,
        "patching": 5,
        "settlement": 4,
        "rut_depth": 9,
    }
    r = rate_segment(q, cfg, observable_only=False)
    assert r.n_assessed == 7
    assert r.published == pytest.approx(
        1.275, abs=0.01
    )  # 8.925 / 7; the code prints 1.3 using its 1.3 rut row
    assert round(r.published, 1) == 1.3 and r.band == "Fair"
    assert {k: v.rating for k, v in r.params.items()}["patching"] == 1.5


def test_rate_segment_observable_only_and_missing(cfg: Config) -> None:
    q = {
        "cracking": 9,
        "ravelling": None,
        "potholes": 0.0,
        "shoving": 5.0,
        "patching": float("nan"),
    }
    r = rate_segment(q, cfg)
    assert set(r.params) == {"cracking", "potholes"}  # shoving not observable; others missing
    assert r.norm == pytest.approx((1.0 * 1.2 + 0.5 * 3.0) / 1.5, abs=0.01)
    assert rate_segment({}, cfg).norm is None and rate_segment({}, cfg).band is None


def test_band_edges(cfg: Config) -> None:
    assert band_of(1.0, cfg) == "Poor" and band_of(1.04, cfg) == "Poor"
    assert (
        band_of(1.1, cfg) == "Fair" and band_of(2.0, cfg) == "Fair" and band_of(2.04, cfg) == "Fair"
    )
    assert band_of(2.1, cfg) == "Good" and band_of(3.0, cfg) == "Good"


def test_fixture_segments_match_truth(run: Path, truth: dict) -> None:  # type: ignore[type-arg]
    sd = art(run, "S08_health", "segment_distress").set_index("segment_id")
    for exp in truth["expected_segments"]:
        row = sd.loc[f"seg_{int(exp['ch_start_m']):05d}"]
        for p, pct in exp["quantities_pct"].items():
            assert row[f"{p}_pct"] == pytest.approx(pct, rel=0.05, abs=1e-6), (exp["ch_start_m"], p)
        assert math.floor(row["rating_irc_norm"] * 10 + 1e-9) / 10 == exp["rating_irc_norm"]
        assert row["band"] == exp["band"] and row["n_params_assessed"] == 4


def test_bounds_bracket_the_rating_and_blind_segment_is_empty(run: Path) -> None:
    sd = art(run, "S08_health", "segment_distress")
    ok = sd[sd["rating_irc_norm"].notna()]
    assert (ok["rating_lo"] <= ok["rating_irc_norm"] + 1e-9).all()
    assert (ok["rating_hi"] >= ok["rating_irc_norm"] - 1e-9).all()
    blind = sd[sd["segment_id"] == "seg_01100"].iloc[0]
    assert (
        pd.isna(blind["rating_irc_norm"])
        and pd.isna(blind["band"])
        and blind["n_params_assessed"] == 0
    )
    assert blind["rating_params"] == "{}"


def test_edge_break_length_and_boundary_assignment(run: Path) -> None:
    sd = art(run, "S08_health", "segment_distress").set_index("segment_id")
    assert sd.loc["seg_00900", "edge_break_m"] == pytest.approx(4.0, rel=0.02)
    # edge_break_2 sits exactly on the 1800 m boundary and must land in segment 1800, not 1700
    assert sd.loc["seg_01800", "edge_break_m"] == pytest.approx(4.0, rel=0.02)
    assert sd.loc["seg_01700", "edge_break_m"] == 0.0


def test_rating_params_json(run: Path) -> None:
    sd = art(run, "S08_health", "segment_distress").set_index("segment_id")
    params = json.loads(sd.loc["seg_00200", "rating_params"])
    assert set(params) == {"cracking", "ravelling", "potholes", "patching"}
    assert params["potholes"]["rating"] == 1.9 and params["potholes"]["weight"] == 0.5


def test_pipeline_is_cached_on_second_run(cfg: Config, run: Path) -> None:
    m = RunManager(run.parent.parent, build_registry(), cfg, "synthetic", run_id=run.name)
    report = m.execute()
    assert report.ran == [] and len(report.cached) == len(build_registry())


# ------------------------------------------------------------------ width profile (S07)
def test_width_between_weights_by_length() -> None:
    from raasta.stages.s07_segments import width_between

    profile = json.dumps([[0.0, 150.0, 7.0], [150.0, 400.0, 14.0]])
    assert width_between(profile, 9.0, 0.0, 100.0) == 7.0
    assert width_between(profile, 9.0, 100.0, 200.0) == pytest.approx((50 * 7 + 50 * 14) / 100)
    assert width_between(profile, 9.0, 300.0, 400.0) == 14.0
    assert width_between(profile, 9.0, 350.0, 450.0) == pytest.approx(
        (50 * 14 + 50 * 9) / 100
    )  # beyond the profile: default
    assert width_between(None, 9.0, 0.0, 100.0) == 9.0 and width_between("", 9.0, 0.0, 100.0) == 9.0


def test_segment_area_follows_the_profile() -> None:
    from raasta.core.config import default_config_dir, load_config
    from raasta.stages.s07_segments import build_segments

    cfg = load_config(default_config_dir())
    centre = LineString([(77.0, 28.45), (77.01, 28.45)])
    base = {
        "corridor_id": "t",
        "length_m": 980.0,
        "osm_way_ids": [1],
        "carriageway_width_m": 10.0,
        "lanes": 3,
        "maxspeed_kmh": 80.0,
        "highway_class": "trunk",
    }
    flat = gpd.GeoDataFrame([{**base, "width_profile": None}], geometry=[centre], crs="EPSG:4326")
    two = gpd.GeoDataFrame(
        [{**base, "width_profile": json.dumps([[0.0, 500.0, 7.0], [500.0, 980.0, 14.0]])}],
        geometry=[centre],
        crs="EPSG:4326",
    )
    empty = pd.DataFrame({"image_id": [], "lon": [], "lat": []})
    qc = pd.DataFrame({"image_id": [], "keep": []})
    a = build_segments(flat, empty, qc, cfg)
    b = build_segments(two, empty, qc, cfg)
    ratio = (b["area_m2"] / a["area_m2"]).to_numpy()
    assert ratio[0] == pytest.approx(0.7, rel=0.02) and ratio[-1] == pytest.approx(
        1.4, rel=0.02
    )  # 7/10 and 14/10


def test_blind_classes_leave_their_parameters_unassessed() -> None:
    from raasta.stages.s08_health import build_segment_distress

    cfg = load_config(default_config_dir())
    segs = pd.DataFrame(
        {
            "segment_id": ["s0"],
            "ch_start_m": [0.0],
            "ch_end_m": [100.0],
            "area_m2": [700.0],
            "imaged_area_m2": [700.0],
            "coverage_frac": [1.0],
            "assessable": [True],
        }
    )
    o = pd.DataFrame(
        [
            {
                "kind": "distress",
                "class_name": "pothole",
                "chainage_m": 50.0,
                "extent_m2": 1.4,
                "extent_lo_m2": 1.0,
                "extent_hi_m2": 2.0,
                "along_m": 1.0,
            }
        ]
    )
    full = build_segment_distress(o, segs, cfg).iloc[0]
    blind = build_segment_distress(
        o, segs, cfg, frozenset({"ravelling", "patch", "edge_break"})
    ).iloc[0]
    assert (
        full["ravelling_pct"] == 0.0
        and np.isnan(blind["ravelling_pct"])
        and np.isnan(blind["patching_pct"])
    )
    assert (
        blind["potholes_pct"] == pytest.approx(0.2)
        and blind["n_params_assessed"] == full["n_params_assessed"] - 2
    )
    assert np.isnan(blind["edge_break_m"]) and full["edge_break_m"] == 0.0
    assert (
        blind["rating_irc_norm"] <= full["rating_irc_norm"]
    )  # unseen ravelling and patching no longer count as perfect


def test_multi_view_confirmation_counts_distinct_frames(cfg: Config) -> None:
    """Objects seen in fewer frames than ``min_views`` are dropped; two boxes in one frame are one view."""
    chain = [100.0, 100.3, 300.0, 500.0, 500.2]
    images = [
        "i1",
        "i2",
        "i3",
        "i4",
        "i4",
    ]  # A: two frames; B: one frame; C: two boxes in the same frame
    n = len(chain)
    proj = pd.DataFrame({
        "det_id": [f"d{k}" for k in range(n)], "ground_x_m": 1.0, "ground_z_m": 8.0, "lon": 77.0, "lat": 28.0,
        "chainage_m": chain, "offset_m": 1.0, "side": "R", "extent_m2": 0.5, "extent_lo_m2": 0.4, "extent_hi_m2": 0.6,
        "along_m": 1.0, "across_m": 0.5, "range_m": 8.0, "valid": True, "reason": None, "calibration_ratio": np.nan,
    })  # fmt: skip
    det = pd.DataFrame(
        {
            "det_id": proj["det_id"],
            "image_id": images,
            "class_name": "pothole",
            "model": "A",
            "score": 0.7,
        }
    )
    crops = pd.DataFrame(columns=["det_id", "image_id", "side", "classifier", "label", "score"])
    every = build_observations(proj, det, crops, cfg)
    assert sorted(every["n_views"]) == [1, 1, 2]
    confirmed = build_observations(proj, det, crops, cfg, min_views_distress=2)
    assert len(confirmed) == 1 and confirmed["chainage_m"].iloc[0] == pytest.approx(100.0, abs=0.5)


def test_multi_view_confirmation_does_not_apply_to_assets(cfg: Config) -> None:
    proj = pd.DataFrame({
        "det_id": ["s1"], "ground_x_m": 4.0, "ground_z_m": 20.0, "lon": 77.0, "lat": 28.0, "chainage_m": [200.0],
        "offset_m": 4.0, "side": "L", "extent_m2": np.nan, "extent_lo_m2": np.nan, "extent_hi_m2": np.nan, "along_m": np.nan,
        "across_m": np.nan, "range_m": 20.0, "valid": True, "reason": None, "calibration_ratio": np.nan,
    })  # fmt: skip
    det = pd.DataFrame(
        {
            "det_id": ["s1"],
            "image_id": ["i1"],
            "class_name": "traffic_sign",
            "model": "B",
            "score": 0.8,
        }
    )
    crops = pd.DataFrame(columns=["det_id", "image_id", "side", "classifier", "label", "score"])
    assert (
        len(build_observations(proj, det, crops, cfg, min_views_distress=2)) == 1
    )  # a sign seen once is kept
