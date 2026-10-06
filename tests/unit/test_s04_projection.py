"""Tests for S06 centreline (D1) and S04 ground projection (D2) on the synthetic fixture."""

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
from raasta.core.run import RunManager
from raasta.stages import build_registry
from raasta.stages.s04_projection import centreline_metric, ground_classes, project_detections
from raasta.stages.s06_centreline import finalise_centreline

FIX = fx.default_fixture_dir()


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def truth() -> dict:  # type: ignore[type-arg]
    return json.loads((FIX / "truth.json").read_text())


@pytest.fixture(scope="module")
def data() -> dict[str, pd.DataFrame]:
    return {n: read_artefact(n, FIX) for n in ("images", "detections", "centreline")}


@pytest.fixture(scope="module")
def projected(data: dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    line, crs = centreline_metric(data["centreline"])  # type: ignore[arg-type]
    return project_detections(data["detections"], data["images"], line, crs, cfg)


# ---- D1: centreline ---------------------------------------------------------------------------
def test_finalise_centreline_recomputes_length(data: dict[str, pd.DataFrame], cfg: Config) -> None:
    gdf = data["centreline"].copy()
    gdf["length_m"] = 1.0  # a wrong value from upstream must not survive
    out = finalise_centreline(gdf, cfg.corridors["synthetic"])  # type: ignore[arg-type]
    assert out["length_m"].iloc[0] == pytest.approx(2200.0, abs=0.05)
    assert out["corridor_id"].iloc[0] == "synthetic"


def test_finalise_centreline_reverse_direction(data: dict[str, pd.DataFrame], cfg: Config) -> None:
    fwd = finalise_centreline(data["centreline"], cfg.corridors["synthetic"])  # type: ignore[arg-type]
    corridor_rev = cfg.corridors["synthetic"].model_copy(update={"direction": "reverse"})
    rev = finalise_centreline(data["centreline"], corridor_rev)  # type: ignore[arg-type]
    a = np.asarray(fwd.geometry.iloc[0].coords)
    b = np.asarray(rev.geometry.iloc[0].coords)
    np.testing.assert_allclose(a[::-1], b)
    assert rev["length_m"].iloc[0] == pytest.approx(fwd["length_m"].iloc[0])


def test_finalise_centreline_rejects_bad_input(data: dict[str, pd.DataFrame], cfg: Config) -> None:
    two = gpd.GeoDataFrame(pd.concat([data["centreline"]] * 2, ignore_index=True), crs="EPSG:4326")
    with pytest.raises(ValueError, match="exactly one row"):
        finalise_centreline(two, cfg.corridors["synthetic"])


# ---- D2: projection against the truth -----------------------------------------------------------
def _match(projected: pd.DataFrame, det: pd.DataFrame, truth: dict) -> pd.DataFrame:  # type: ignore[type-arg]
    rows = projected.merge(det[["det_id", "class_name"]], on="det_id")
    by_class: dict[str, list[dict]] = {}  # type: ignore[type-arg]
    for o in truth["objects"]:
        by_class.setdefault(o["class_name"], []).append(o)
    matched = []
    for r in rows.itertuples():
        signed = r.offset_m * (1 if r.side == "R" else -1 if r.side == "L" else 0)
        best = min(
            by_class[r.class_name],
            key=lambda o: math.hypot(o["chainage_m"] - r.chainage_m, o["offset_m"] - signed),
        )
        err = math.hypot(best["chainage_m"] - r.chainage_m, best["offset_m"] - signed)
        matched.append((r.det_id, best["id"], err))
    return pd.DataFrame(matched, columns=["det_id", "object_id", "err_m"])


def test_every_projection_lands_on_its_true_object(
    projected: pd.DataFrame, data: dict[str, pd.DataFrame], truth: dict
) -> None:  # type: ignore[type-arg]
    m = _match(projected, data["detections"], truth).merge(
        projected[["det_id", "truncated"]], on="det_id"
    )
    assert len(m) == len(data["detections"])
    assert m.loc[~m["truncated"], "err_m"].max() < 0.1
    assert (
        m.loc[m["truncated"], "err_m"].max() < 5.0
    )  # a cut box is centred on its near part, not the whole object
    assert set(m["object_id"]) == {o["id"] for o in truth["objects"]}


def test_ground_extents_match_truth_within_2_percent(
    projected: pd.DataFrame, data: dict[str, pd.DataFrame], truth: dict, cfg: Config
) -> None:  # type: ignore[type-arg]
    m = _match(projected, data["detections"], truth).merge(projected, on="det_id")
    objs = {o["id"]: o for o in truth["objects"]}
    ground = ground_classes(cfg)
    checked = 0
    for r in m.itertuples():
        o = objs[r.object_id]
        if o["class_name"] not in ground:
            continue
        if r.truncated:  # only the part within range is measured
            assert 0 < r.extent_m2 < o["extent_m2"] * 1.02 and r.along_m < o["along_m"], r.object_id
            continue
        checked += 1
        assert r.extent_m2 == pytest.approx(o["extent_m2"], rel=0.02), r.object_id
        assert r.along_m == pytest.approx(o["along_m"], rel=0.02)
        assert r.across_m == pytest.approx(o["across_m"], rel=0.02)
    assert checked > 100


def test_uprights_have_no_extent(projected: pd.DataFrame, data: dict[str, pd.DataFrame]) -> None:
    classes = (
        data["detections"].set_index("det_id").loc[projected["det_id"], "class_name"].to_numpy()
    )
    mask = np.isin(classes, ["traffic_sign", "crash_barrier", "delineator"])
    assert mask.sum() > 0
    sub = projected[mask]
    assert (
        sub["extent_m2"].isna().all()
        and sub["along_m"].isna().all()
        and sub["across_m"].isna().all()
    )
    assert sub["chainage_m"].notna().all()


def test_validity_follows_range_limits(
    projected: pd.DataFrame, data: dict[str, pd.DataFrame], cfg: Config
) -> None:
    pc = cfg.pipeline.projection
    classes = (
        data["detections"].set_index("det_id").loc[projected["det_id"], "class_name"].to_numpy()
    )
    ground = np.isin(classes, list(ground_classes(cfg)))
    far = projected["reason"] == "too_far"
    assert far.any() and projected["valid"].any()
    assert not projected.loc[far, "valid"].any()
    g = projected[ground]
    zf = g["range_m"] + g["along_m"]
    assert ((g["reason"] == "too_far") == (zf > pc.z_max_m)).all()
    # positions of invalid (too far) rows are still computed
    assert projected.loc[far, "chainage_m"].notna().all()
    u = projected[~ground]
    assert ((u["reason"] == "too_far") == (u["range_m"] > pc.z_max_asset_m)).all()
    assert set(projected["reason"].dropna()) <= {"too_far"}


def test_extent_bounds_scale_with_camera_height(projected: pd.DataFrame, cfg: Config) -> None:
    h = cfg.pipeline.projection.camera_height
    g = projected[projected["extent_m2"].notna()]
    np.testing.assert_allclose(
        g["extent_lo_m2"], g["extent_m2"] * (h.lo_m.value / h.nominal_m.value) ** 2
    )
    np.testing.assert_allclose(
        g["extent_hi_m2"], g["extent_m2"] * (h.hi_m.value / h.nominal_m.value) ** 2
    )
    assert (g["extent_lo_m2"] < g["extent_m2"]).all() and (g["extent_hi_m2"] > g["extent_m2"]).all()


def test_side_and_offset_conventions(
    projected: pd.DataFrame, data: dict[str, pd.DataFrame], truth: dict
) -> None:  # type: ignore[type-arg]
    m = _match(projected, data["detections"], truth).merge(projected, on="det_id")
    objs = {o["id"]: o for o in truth["objects"]}
    for r in m.itertuples():
        o = objs[r.object_id]
        assert (
            r.side == ("R" if o["offset_m"] > 0 else "L" if o["offset_m"] < 0 else "C")
            or abs(o["offset_m"]) < 0.01
        )


def test_missing_heading_and_unknown_image(data: dict[str, pd.DataFrame], cfg: Config) -> None:
    line, crs = centreline_metric(data["centreline"])  # type: ignore[arg-type]
    images = data["images"].copy()
    det = data["detections"].iloc[:6].copy()
    images.loc[images["image_id"] == det.iloc[0]["image_id"], "heading_deg"] = np.nan
    det.loc[det.index[1], "image_id"] = "nope"
    out = project_detections(det, images, line, crs, cfg).set_index("det_id")
    assert out.loc[det.iloc[0]["det_id"], "reason"] == "no_heading"
    assert out.loc[det.iloc[1]["det_id"], "reason"] == "unknown_image"
    assert not out.loc[[det.iloc[0]["det_id"], det.iloc[1]["det_id"]], "valid"].any()
    assert (
        out.loc[det.iloc[0]["det_id"], "chainage_m"] != out.loc[det.iloc[0]["det_id"], "chainage_m"]
    )  # NaN


def test_intrinsics_fallback_uses_default_fov(data: dict[str, pd.DataFrame], cfg: Config) -> None:
    line, crs = centreline_metric(data["centreline"])  # type: ignore[arg-type]
    images = data["images"].copy()
    det = data["detections"].iloc[:20]
    base = project_detections(det, images, line, crs, cfg)
    images[["fx", "fy", "cx", "cy"]] = np.nan
    fallback = project_detections(det, images, line, crs, cfg)
    f_default = 1920 / (
        2 * math.tan(math.radians(cfg.pipeline.projection.default_hfov_deg.value) / 2)
    )
    assert f_default != 1000.0
    assert not np.allclose(base["ground_z_m"].fillna(0), fallback["ground_z_m"].fillna(0))


def test_horizon_override_changes_depth(data: dict[str, pd.DataFrame], cfg: Config) -> None:
    line, crs = centreline_metric(data["centreline"])  # type: ignore[arg-type]
    det = data["detections"].iloc[:40]
    base = project_detections(det, data["images"], line, crs, cfg)
    seq = data["images"]["sequence_id"].iloc[0]
    shifted = project_detections(det, data["images"], line, crs, cfg, horizon_rows={seq: 530.0})
    assert not np.allclose(base["range_m"].fillna(0), shifted["range_m"].fillna(0))


def test_west_heading_scenario(cfg: Config) -> None:
    """A west-bound road (PLAN D2): forward is -east and right is north."""
    crs = geo.metric_crs(*fx.ORIGIN_LONLAT)
    x0, y0 = geo.lonlat_to_xy(crs, *fx.ORIGIN_LONLAT)
    line = LineString([(float(x0), float(y0)), (float(x0) - 300.0, float(y0))])
    pose_ch = 60.0
    cam = geo.point_at(line, pose_ch, fx.CAM.lateral_offset_m)
    hr = math.radians(geo.bearing_deg(line, pose_ch))
    pose = fx.Pose(
        0,
        pose_ch,
        cam.x,
        cam.y,
        math.degrees(hr),
        (math.sin(hr), math.cos(hr)),
        (math.cos(hr), -math.sin(hr)),
    )
    assert pose.heading_deg == pytest.approx(270.0)
    obj = fx.GroundObject("t1", "A", "pothole", 70.0, 1.2, 0.6, 0.5, True)
    box = fx.render_ground(line, pose, obj)
    assert box is not None
    u1, v1, u2, v2, _ = box
    lon, lat = geo.xy_to_lonlat(crs, cam.x, cam.y)
    images = pd.DataFrame(
        [
            {
                "image_id": "w1",
                "sequence_id": "s",
                "lon": float(lon),
                "lat": float(lat),
                "heading_deg": 270.0,
                "fx": 1000.0,
                "fy": 1000.0,
                "cx": 960.0,
                "cy": 540.0,
                "width": 1920,
                "height": 1080,
            }
        ]
    )
    det = pd.DataFrame(
        [
            {
                "det_id": "d1",
                "image_id": "w1",
                "class_name": "pothole",
                "x1": u1,
                "y1": v1,
                "x2": u2,
                "y2": v2,
            }
        ]
    )
    out = project_detections(det, images, line, crs, cfg).iloc[0]
    assert out["chainage_m"] == pytest.approx(70.0, abs=0.05)
    assert out["offset_m"] == pytest.approx(1.2, abs=0.05) and out["side"] == "R"
    # an uncertain horizon widens the extent bounds, never the central value
    wide = project_detections(det, images, line, crs, cfg, horizon_sd_px=30.0).iloc[0]
    assert wide["extent_m2"] == pytest.approx(out["extent_m2"])
    assert wide["extent_lo_m2"] < out["extent_lo_m2"] and wide["extent_hi_m2"] > out["extent_hi_m2"]
    assert out["extent_m2"] == pytest.approx(0.6 * 0.5 * math.pi / 4, rel=0.02)
    assert bool(out["valid"])


# ---- stages through the run manager -----------------------------------------------------------
def test_projection_stage_runs_and_caches(cfg: Config, tmp_path: Path) -> None:
    m = RunManager(tmp_path / "data", build_registry(), cfg, "synthetic")
    first = m.execute(until_stage="S04")
    upstream = {"S01", "S02", "S03", "S04", "S06"}
    assert set(first.ran) == upstream
    assert set(first.skipped) == set(build_registry().ids()) - upstream
    proj = read_artefact("projections", m.run_dir / "S04_projection")
    assert len(proj) == len(read_artefact("detections", FIX))
    assert proj["valid"].sum() > 0
    centre = read_artefact("centreline", m.run_dir / "S06_centreline")
    assert centre["length_m"].iloc[0] == pytest.approx(2200.0, abs=0.05)
    again = RunManager(tmp_path / "data", build_registry(), cfg, "synthetic", run_id=m.run_id)
    second = again.execute(until_stage="S04")
    assert second.ran == [] and len(second.cached) == 5


def test_real_corridor_without_osm_fails_clearly(cfg: Config, tmp_path: Path) -> None:
    corridor = cfg.corridors["synthetic"].model_copy(update={"id": "real", "imagery": "mapillary"})
    cfg2 = cfg.model_copy(update={"corridors": {**cfg.corridors, "real": corridor}})
    from raasta.core.stage import StageError

    m = RunManager(tmp_path / "data", build_registry(), cfg2, "real")
    with pytest.raises(StageError, match="no osm block"):
        m.execute()


def test_sign_above_the_horizon_is_placed_by_its_size(cfg: Config) -> None:
    """A sign panel on a pole never touches the image below the horizon; its depth comes from its width."""
    crs = geo.metric_crs(*fx.ORIGIN_LONLAT)
    x0, y0 = (float(v) for v in geo.lonlat_to_xy(crs, *fx.ORIGIN_LONLAT))
    line = LineString([(x0, y0), (x0 + 300.0, y0)])  # eastbound
    lon, lat = geo.xy_to_lonlat(crs, x0 + 50.0, y0)
    images = pd.DataFrame([{"image_id": "s1", "sequence_id": "s", "lon": float(lon), "lat": float(lat), "heading_deg": 90.0,
                            "fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 540.0, "width": 1920, "height": 1080}])  # fmt: skip
    width = 1000.0 * cfg.pipeline.projection.sign_panel_width_m.value / 15.0  # a panel 15 m ahead
    det = pd.DataFrame(
        [
            {
                "det_id": "d",
                "image_id": "s1",
                "class_name": "traffic_sign",
                "x1": 1260.0,
                "y1": 380.0,
                "x2": 1260.0 + width,
                "y2": 380.0 + width,
            }
        ]
    )
    out = project_detections(det, images, line, crs, cfg).iloc[0]
    assert bool(out["valid"]) and out["chainage_m"] == pytest.approx(65.0, abs=0.1)
    assert out["side"] == "R" and out["offset_m"] == pytest.approx(
        (1260.0 + width / 2 - 960.0) * 15.0 / 1000.0, abs=0.05
    )
    assert out["range_m"] == pytest.approx(15.0) and pd.isna(out["extent_m2"])


def test_far_sign_placed_by_size_is_marked(cfg: Config) -> None:
    crs = geo.metric_crs(*fx.ORIGIN_LONLAT)
    x0, y0 = (float(v) for v in geo.lonlat_to_xy(crs, *fx.ORIGIN_LONLAT))
    line = LineString([(x0, y0), (x0 + 300.0, y0)])
    lon, lat = geo.xy_to_lonlat(crs, x0 + 50.0, y0)
    images = pd.DataFrame([{"image_id": "s1", "sequence_id": "s", "lon": float(lon), "lat": float(lat), "heading_deg": 90.0,
                            "fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 540.0, "width": 1920, "height": 1080}])  # fmt: skip
    w = 1000.0 * cfg.pipeline.projection.sign_panel_width_m.value / 100.0  # 100 m ahead
    det = pd.DataFrame(
        [
            {
                "det_id": "d",
                "image_id": "s1",
                "class_name": "traffic_sign",
                "x1": 1000.0,
                "y1": 400.0,
                "x2": 1000.0 + w,
                "y2": 400.0 + w,
            }
        ]
    )
    out = project_detections(det, images, line, crs, cfg).iloc[0]
    assert out["reason"] == "too_far_by_size" and not bool(out["valid"])


def test_ground_box_past_the_near_limit_is_trimmed(
    data: dict[str, pd.DataFrame], cfg: Config
) -> None:
    """A crack box running off the bottom of a wide-angle frame is measured from z_min out, not dropped."""
    line, crs = centreline_metric(data["centreline"])  # type: ignore[arg-type]
    det = data["detections"]
    one = det[det["class_name"] == "alligator_crack"].head(1).copy()
    img = data["images"].set_index("image_id").loc[one["image_id"].iloc[0]]
    pc = cfg.pipeline.projection
    h = pc.camera_height.nominal_m.value
    fy = float(img["fy"]) if pd.notna(img["fy"]) else float(img["fx"])
    v_h = float(img["cy"]) if pd.notna(img["cy"]) else float(img["height"]) / 2
    row = lambda z: v_h + fy * h / z  # noqa: E731
    one[["y1", "y2"]] = [row(8.0), row(2.8)]  # 2.8 m to 8 m ahead: the nearest 0.2 m is too close
    p = project_detections(one, data["images"], line, crs, cfg).iloc[0]
    assert p["valid"] and p["truncated"]
    assert p["range_m"] == pytest.approx(pc.z_min_m, rel=1e-6)
    assert p["along_m"] == pytest.approx(8.0 - pc.z_min_m, rel=1e-6)
