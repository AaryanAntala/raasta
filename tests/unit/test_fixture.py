"""Tests for the synthetic corridor fixture (task A6, IMPLEMENTATION A6, PLAN §13)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point
from typer.testing import CliRunner

from raasta import fixture as fx
from raasta.cli import app
from raasta.core import geo
from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.contracts import validate_frame

COMMITTED = fx.default_fixture_dir()
ARTEFACTS = ["images", "images_qc", "detections", "crop_labels", "centreline"]


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def built(cfg: Config) -> fx.Fixture:
    return fx.build(cfg)


@pytest.fixture(scope="module")
def truth() -> dict:  # type: ignore[type-arg]
    return json.loads((COMMITTED / "truth.json").read_text())


@pytest.fixture(scope="module")
def committed() -> dict[str, pd.DataFrame]:
    return {name: read_artefact(name, COMMITTED) for name in ARTEFACTS}


# ---- idempotence and committed files ----------------------------------------------------------
def test_build_is_deterministic(cfg: Config, tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    fx.build_fixture(a, cfg)
    fx.build_fixture(b, cfg)
    for name in ARTEFACTS:
        da, db = read_artefact(name, a), read_artefact(name, b)
        if isinstance(da, gpd.GeoDataFrame):
            assert da.geometry.equals(db.geometry)
            da, db = (
                pd.DataFrame(da.drop(columns="geometry")),
                pd.DataFrame(db.drop(columns="geometry")),
            )
        pd.testing.assert_frame_equal(da, db)
    for name in ("truth.json", "osm_features.json", "README.md"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def assert_close(a: object, b: object, path: str = "") -> None:
    """Equal structure and values, with floats compared to 1e-9."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-9), path
    else:
        assert a == b, path


def test_committed_fixture_is_up_to_date(
    cfg: Config, built: fx.Fixture, committed: dict[str, pd.DataFrame]
) -> None:
    """If this fails, run `make fixture` and commit the regenerated files."""
    pairs = {
        "images": built.images,
        "images_qc": built.images_qc,
        "detections": built.detections,
        "crop_labels": built.crop_labels,
    }
    for name, fresh in pairs.items():
        stored = committed[name]
        assert len(fresh) == len(stored), name
        pd.testing.assert_frame_equal(
            validate_frame(name, fresh).reset_index(drop=True),
            pd.DataFrame(stored).reset_index(drop=True),
            check_dtype=False,
        )
    assert built.centreline.geometry.iloc[0].equals_exact(
        committed["centreline"].geometry.iloc[0], 1e-9
    )
    # numbers within 1e-9 (projection maths differs in the last digits between platforms), everything else exact
    assert_close(
        json.loads((COMMITTED / "truth.json").read_text()), json.loads(json.dumps(built.truth))
    )
    assert_close(
        json.loads((COMMITTED / "osm_features.json").read_text()),
        json.loads(json.dumps(built.osm_features)),
    )


def test_committed_files_satisfy_contracts(committed: dict[str, pd.DataFrame]) -> None:
    assert set(committed) == set(ARTEFACTS)
    assert all(len(df) > 0 for df in committed.values())


# ---- geometry ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def centreline_xy(committed: dict[str, pd.DataFrame]) -> tuple[LineString, object]:
    gdf = committed["centreline"]
    lon, lat = np.asarray(gdf.geometry.iloc[0].coords).T
    crs = geo.metric_crs(float(lon[0]), float(lat[0]))
    x, y = geo.lonlat_to_xy(crs, lon, lat)
    return LineString(np.column_stack([x, y])), crs


def test_length_and_vertex_spacing(centreline_xy: tuple[LineString, object], truth: dict) -> None:  # type: ignore[type-arg]
    line, _ = centreline_xy
    assert line.length == pytest.approx(2200.0, abs=0.05)
    assert truth["total_length_m"] == pytest.approx(line.length, abs=1e-3)
    seg = np.hypot(*np.diff(np.asarray(line.coords), axis=0).T)
    assert np.allclose(seg, 5.0, atol=0.01)


def test_curve_radii_recovered_from_centreline(
    centreline_xy: tuple[LineString, object], truth: dict
) -> None:  # type: ignore[type-arg]
    line, _ = centreline_xy
    pts = geo.resample(line, 5.0)
    ch = np.arange(len(pts)) * 5.0
    for c in truth["curves"]:
        length = c["ch_end_m"] - c["ch_start_m"]
        # use a window that stays inside the curve around its middle points
        window = 25.0 if length <= 60 else 50.0
        radii = geo.curvature_radius(pts, window)
        margin = window / 2 + 5.0
        mid = (ch >= c["ch_start_m"] + margin) & (ch <= c["ch_end_m"] - margin)
        got = radii[mid]
        assert len(got) > 0, c["id"]
        assert np.all(np.abs(got - c["radius_m"]) / c["radius_m"] < 0.05), c["id"]
    radii = geo.curvature_radius(pts, 50.0)
    tangent = (ch >= 40) & (ch <= 360)
    assert np.all(np.isinf(radii[tangent]))


def test_curve_directions(centreline_xy: tuple[LineString, object], truth: dict) -> None:  # type: ignore[type-arg]
    line, _ = centreline_xy
    for c in truth["curves"]:
        b0 = geo.bearing_deg(line, c["ch_start_m"] + 1)
        b1 = geo.bearing_deg(line, c["ch_end_m"] - 1)
        turn = geo.angle_diff_deg(b1, b0)
        assert (turn > 0) == (c["direction"] == "right")  # right turn = bearing increases
        # bearings come from the 5 m chords at both ends, so one chord of turn is not seen
        expect = math.degrees((c["ch_end_m"] - c["ch_start_m"] - fx.STEP_M) / c["radius_m"])
        assert abs(turn) == pytest.approx(expect, rel=0.02)


# ---- expected outcomes written into truth -----------------------------------------------------
def test_curve_warrants_and_reverse_bends(truth: dict) -> None:  # type: ignore[type-arg]
    warrant = {c["id"]: c["warrants_curve_sign"] for c in truth["curves"]}
    assert warrant == {
        "curve_1": True,
        "curve_2": True,
        "curve_3": False,
        "curve_4": False,
        "curve_5": False,
    }
    rb = {tuple(r["curves"]): r for r in truth["reverse_bends"]}
    assert (
        rb[("curve_1", "curve_2")]["tangent_m"] == 110
        and rb[("curve_1", "curve_2")]["warrants_reverse_bend_sign"]
    )
    assert (
        rb[("curve_4", "curve_5")]["tangent_m"] == 130
        and not rb[("curve_4", "curve_5")]["warrants_reverse_bend_sign"]
    )
    assert not rb[("curve_2", "curve_3")][
        "warrants_reverse_bend_sign"
    ]  # same direction? no: 260 m tangent
    assert math.isclose(
        next(c for c in truth["curves"] if c["id"] == "curve_3")["v_safe_kmh"], 105.7, abs_tol=0.1
    )


def test_expected_segments_match_hand_calculation(truth: dict) -> None:  # type: ignore[type-arg]
    seg = {s["ch_start_m"]: s for s in truth["expected_segments"]}
    assert set(seg) == {0.0, 200.0, 800.0}
    assert seg[0.0]["rating_irc_norm"] == 3.0 and seg[0.0]["band"] == "Good"
    # five potholes of 0.6 x 0.5 m ellipses over 700 m2
    assert seg[200.0]["quantities_pct"]["potholes"] == pytest.approx(
        5 * 0.6 * 0.5 * math.pi / 4 / 700 * 100, abs=1e-5
    )
    assert seg[200.0]["param_ratings"]["potholes"] == 1.9
    assert seg[200.0]["rating_irc_norm"] == 2.8
    # ten 2 x 2 m alligator patches over 700 m2 = 5.714 %, Fair for cracking
    assert seg[800.0]["quantities_pct"]["cracking"] == pytest.approx(40 / 700 * 100, abs=1e-5)
    assert seg[800.0]["param_ratings"]["cracking"] == 1.8
    assert seg[800.0]["rating_irc_norm"] == 2.6


def test_expected_findings_cover_the_five_checks(truth: dict) -> None:  # type: ignore[type-arg]
    f = truth["expected_findings"]
    kinds = {(x["rule_id"], x["finding_type"], x.get("side")) for x in f}
    assert ("CURVE_WARNING_SIGN", "missing", None) in kinds
    assert ("SCHOOL_AHEAD", "faded", None) in kinds
    assert ("BARRIER_BRIDGE_APPROACH", "damaged", "L") in kinds
    assert ("REVERSE_BEND_SIGN", "missing", None) in kinds
    none = {(x["rule_id"], x["target"]) for x in truth["no_requirement"]}
    assert ("CURVE_WARNING_SIGN", "curve_3") in none
    assert ("REVERSE_BEND_SIGN", "curve_4+curve_5") in none
    # siting window for curve 2 per IRC:67 Table 15.1 (above 80 km/h: 180-245 m before the curve)
    curve2 = next(x for x in f if x["target"] == "curve_2")
    assert curve2["window_m"] == [385.0, 450.0]


# ---- images -----------------------------------------------------------------------------------
def test_images_spacing_gap_and_pose(committed: dict[str, pd.DataFrame], truth: dict) -> None:  # type: ignore[type-arg]
    qc = committed["images_qc"]
    ch = np.sort(qc["chainage_m"].to_numpy(dtype=float))
    assert len(qc) == truth["n_images"] == len(committed["images"])
    assert not np.any((ch > 1100.5) & (ch < 1199.5))  # the gap
    steps = np.diff(ch[ch <= 1100.5])
    assert np.allclose(steps, 5.0, atol=0.05)
    assert np.allclose(qc["offset_m"].to_numpy(dtype=float), 1.75, atol=0.01)
    assert qc["heading_delta_deg"].max() < 0.5
    assert not qc["is_night"].any() and qc["keep"].all()
    imgs = committed["images"]
    assert imgs["captured_at"].is_monotonic_increasing
    assert imgs["fx"].eq(1000.0).all() and imgs["width"].eq(1920).all()


# ---- the key property: detections invert back to the truth ------------------------------------
def _invert_ground(
    box: tuple[float, float, float, float], cam: dict
) -> tuple[float, float, float, float]:  # type: ignore[type-arg]
    """Independent implementation of the inversion in the fixture module docstring."""
    f, cx, cy, h = cam["f"], cam["cx"], cam["cy"], cam["height_m"]
    u1, v1, u2, v2 = box
    zn = f * h / (v2 - cy)
    zf = f * h / (v1 - cy)
    if u1 >= cx:
        x1, x2 = (u1 - cx) * zf / f, (u2 - cx) * zn / f
    elif u2 <= cx:
        x1, x2 = (u1 - cx) * zn / f, (u2 - cx) * zf / f
    else:
        x1, x2 = (u1 - cx) * zn / f, (u2 - cx) * zn / f
    return (x1 + x2) / 2, (zn + zf) / 2, (x2 - x1) * (zf - zn), zn


def _invert_upright(box: tuple[float, float, float, float], cam: dict) -> tuple[float, float]:  # type: ignore[type-arg]
    f, cx, cy, h = cam["f"], cam["cx"], cam["cy"], cam["height_m"]
    u1, _, u2, v2 = box
    z = f * h / (v2 - cy)
    return ((u1 + u2) / 2 - cx) * z / f, z


def test_every_detection_inverts_to_a_true_object(
    committed: dict[str, pd.DataFrame],
    truth: dict,
    centreline_xy: tuple[LineString, object],  # type: ignore[type-arg]
) -> None:
    line, crs = centreline_xy
    cam = truth["camera"]
    imgs = committed["images"].set_index("image_id")
    objs = truth["objects"]
    by_class: dict[str, list[dict]] = {}  # type: ignore[type-arg]
    for o in objs:
        by_class.setdefault(o["class_name"], []).append(o)

    seen: dict[str, int] = {}
    for d in committed["detections"].itertuples():
        cam_row = imgs.loc[d.image_id]
        cx_, cy_ = geo.lonlat_to_xy(crs, cam_row["lon"], cam_row["lat"])  # type: ignore[arg-type]
        heading = float(cam_row["heading_deg"])
        box = (d.x1, d.y1, d.x2, d.y2)
        cands = by_class[d.class_name]
        if cands[0]["kind"] == "ground":
            x_mid, z_mid, area, _ = _invert_ground(box, cam)
        else:
            x_mid, z_mid = _invert_upright(box, cam)
            area = 0.0
        de, dn = geo.camera_to_world_offset(x_mid, z_mid, heading)
        px, py = float(cx_) + de, float(cy_) + dn
        ch, off, side = geo.locate(line, Point(px, py))
        signed = off * side
        best = min(cands, key=lambda o: math.hypot(o["chainage_m"] - ch, o["offset_m"] - signed))
        err = math.hypot(best["chainage_m"] - ch, best["offset_m"] - signed)
        assert err < 0.1, (
            f"{d.det_id} {d.class_name}: recovered ({ch:.2f}, {signed:.2f}), nearest {best['id']} err {err:.3f}"
        )
        if best["kind"] == "ground":
            tol = 0.02 * best["along_m"] * best["across_m"] + 1e-6
            expected_box_area = best["along_m"] * best["across_m"]  # footprint of the rectangle
            assert abs(area - expected_box_area) < tol + 0.01 * expected_box_area, (
                f"{best['id']}: {area} vs {expected_box_area}"
            )
        seen[best["id"]] = seen.get(best["id"], 0) + 1

    assert set(seen) == {o["id"] for o in objs}, "some truth objects were never detected"
    for o in objs:
        assert seen[o["id"]] == o["n_views"]


def test_boxes_are_inside_the_image_and_ordered(committed: dict[str, pd.DataFrame]) -> None:
    d = committed["detections"]
    assert (d["x1"] < d["x2"]).all() and (d["y1"] < d["y2"]).all()
    assert (
        (d["x1"] >= 0).all()
        and (d["x2"] <= 1920).all()
        and (d["y1"] >= 0).all()
        and (d["y2"] <= 1080).all()
    )
    assert d["score"].between(0.5, 0.95).all()
    assert set(d["model"]) == {"A", "B"}
    assert d["det_id"].is_unique


def test_class_ids_follow_the_taxonomy(committed: dict[str, pd.DataFrame], cfg: Config) -> None:
    a, b = cfg.taxonomy.model_a.ids(), cfg.taxonomy.model_b.ids()
    for row in committed["detections"].itertuples():
        ids = a if row.model == "A" else b
        assert ids[row.class_name] == row.class_id


def test_every_object_is_seen_and_most_several_times(truth: dict) -> None:  # type: ignore[type-arg]
    views = {o["id"]: o["n_views"] for o in truth["objects"]}
    assert min(views.values()) >= 2  # the delineator beside the imaging gap is the weakest
    assert views["delineator_1150"] == 2
    assert sum(v >= 3 for v in views.values()) >= len(views) - 1
    assert all(views[o["id"]] >= 3 for o in truth["objects"] if o["class_name"] == "pothole")
    assert len({o["id"] for o in truth["objects"] if o["class_name"] == "pothole"}) == 5


def test_potholes_are_separated_by_more_than_dedup_eps(truth: dict, cfg: Config) -> None:  # type: ignore[type-arg]
    eps = cfg.pipeline.dedup.distress_eps_m
    p = [o for o in truth["objects"] if o["class_name"] == "pothole"]
    for i, a in enumerate(p):
        for b in p[i + 1 :]:
            assert (
                math.hypot(a["chainage_m"] - b["chainage_m"], a["offset_m"] - b["offset_m"]) > eps
            )


# ---- crop labels and drainage -----------------------------------------------------------------
def test_crop_labels(committed: dict[str, pd.DataFrame], truth: dict) -> None:  # type: ignore[type-arg]
    crops = committed["crop_labels"]
    dets = committed["detections"].set_index("det_id")
    e = crops[crops["classifier"] == "E"]
    assert len(e) == 2 * truth["n_images"]
    assert e["det_id"].isna().all() and set(e["side"]) == {"L", "R"}
    c = crops[crops["classifier"] == "C"]
    assert set(c["label"]) == {"speed_limit", "curve_right", "school_ahead"}
    assert (dets.loc[c["det_id"], "class_name"] == "traffic_sign").all()
    d = crops[crops["classifier"] == "D"]
    assert set(d["label"]) == {"ok", "faded", "damaged"}


def test_expected_drainage(truth: dict) -> None:  # type: ignore[type-arg]
    exp = {(r["segment_index"], r["side"]): r for r in truth["expected_drainage"]}
    assert exp[(5, "L")]["expected_state"] == "drain_blocked"
    assert exp[(8, "R")]["expected_state"] == "drain_blocked"
    assert exp[(14, "L")]["expected_state"] == "no_drain_visible"
    assert exp[(3, "L")]["expected_state"] == "drain_clear"
    # the imaging gap leaves segment 11 with a single image: not visible
    assert exp[(11, "L")]["n_images"] < 3 and exp[(11, "L")]["expected_state"] == "not_visible"
    assert len(exp) == 2 * 22


def test_osm_stub(committed: dict[str, pd.DataFrame]) -> None:
    data = json.loads((COMMITTED / "osm_features.json").read_text())
    assert data["way"]["highway"] == "primary" and data["way"]["maxspeed"] == 100
    types = {f["type"] for f in data["features"]}
    assert types == {"junction", "school", "bridge"}


# ---- CLI --------------------------------------------------------------------------------------
def test_cli_fixture_build(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["fixture", "build", "--out", str(tmp_path / "fx")])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "fx" / "truth.json").exists()
