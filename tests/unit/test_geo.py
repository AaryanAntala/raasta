"""Tests for geometry utilities (task A5, PLAN §8.4, §8.7)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point

from raasta.core import geo


# ---- helpers ---------------------------------------------------------------------------------
def arc_points(radius: float, step: float = 5.0, length: float = 200.0) -> np.ndarray:
    """Points every ``step`` m along a circular arc of the given radius (starts heading east)."""
    s = np.arange(0.0, length + 1e-9, step)
    theta = s / radius
    return np.column_stack([radius * np.sin(theta), radius * (1 - np.cos(theta))])


def wiggly_line() -> LineString:
    return LineString([(0, 0), (100, 0), (150, 40), (150, 140), (260, 190)])


# ---- metric CRS ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("lon", "lat", "epsg"),
    [(77.2, 28.6, 32643), (85.1, 25.6, 32645), (72.8, 19.0, 32643), (-0.1, 51.5, 32630)],
)
def test_metric_crs_northern(lon: float, lat: float, epsg: int) -> None:
    assert geo.metric_crs(lon, lat).to_epsg() == epsg


def test_metric_crs_southern_and_invalid() -> None:
    assert geo.metric_crs(151.2, -33.9).to_epsg() == 32756
    with pytest.raises(ValueError):
        geo.metric_crs(200.0, 10.0)
    assert geo.metric_crs(180.0, 10.0).to_epsg() == 32660  # clamped to zone 60


def test_lonlat_xy_round_trip() -> None:
    crs = geo.metric_crs(77.2, 28.6)
    lon = np.array([77.2, 77.25, 77.31])
    lat = np.array([28.6, 28.62, 28.7])
    x, y = geo.lonlat_to_xy(crs, lon, lat)
    lon2, lat2 = geo.xy_to_lonlat(crs, x, y)
    np.testing.assert_allclose(lon2, lon, atol=1e-9)
    np.testing.assert_allclose(lat2, lat, atol=1e-9)
    # scalars work too
    sx, sy = geo.lonlat_to_xy(crs, 77.2, 28.6)
    assert sx.shape == () and sy.shape == ()


# ---- locate / point_at -----------------------------------------------------------------------
def test_locate_basic_and_sides() -> None:
    line = LineString([(0, 0), (100, 0)])  # heading east
    ch, off, side = geo.locate(line, Point(30, 4))  # north of an east-bound line = left
    assert ch == pytest.approx(30) and off == pytest.approx(4) and side == -1
    ch, off, side = geo.locate(line, Point(30, -4))  # south = right
    assert side == 1 and off == pytest.approx(4)
    ch, off, side = geo.locate(line, Point(30, 0))
    assert (off, side) == (0.0, 0)


def test_side_convention_heading_north() -> None:
    line = LineString([(0, 0), (0, 100)])  # heading north: east is right
    assert geo.locate(line, Point(3, 50))[2] == 1
    assert geo.locate(line, Point(-3, 50))[2] == -1


def test_locate_beyond_the_ends() -> None:
    line = LineString([(0, 0), (100, 0)])
    ch, off, _ = geo.locate(line, Point(-10, 0))
    assert ch == 0 and off == pytest.approx(10)
    ch, off, _ = geo.locate(line, Point(130, 0))
    assert ch == pytest.approx(100) and off == pytest.approx(30)


def test_point_at_round_trip_within_1cm() -> None:
    """On a smooth line (1 m vertices, R = 300 m) offset points project back within 1 cm."""
    line = LineString(arc_points(300.0, step=1.0, length=250.0))
    rng = np.random.default_rng(1)
    for ch in rng.uniform(5, line.length - 5, 60):
        for signed in (-3.0, -1.5, 0.0, 1.5, 3.0):
            p = geo.point_at(line, float(ch), signed)
            ch2, off2, side2 = geo.locate(line, p)
            assert abs(ch2 - ch) < 0.01
            assert abs(off2 - abs(signed)) < 0.01
            assert side2 == (0 if signed == 0 else (1 if signed > 0 else -1))


def test_point_at_offsets_are_right_positive() -> None:
    line = LineString([(0, 0), (100, 0)])
    right = geo.point_at(line, 10, 2.0)
    left = geo.point_at(line, 10, -2.0)
    assert (right.x, right.y) == (pytest.approx(10), pytest.approx(-2.0))
    assert (left.x, left.y) == (pytest.approx(10), pytest.approx(2.0))
    clamped = geo.point_at(line, 500.0)
    assert clamped.x == pytest.approx(100)


def test_chainage_is_monotonic_along_the_line() -> None:
    line = wiggly_line()
    pts = geo.resample(line, 5.0)
    ch, _, _ = geo.locate_many(line, pts[:, 0], pts[:, 1])
    assert np.all(np.diff(ch) > 0)


def test_locate_many_matches_locate() -> None:
    line = wiggly_line()
    rng = np.random.default_rng(7)
    xs = rng.uniform(-20, 280, 40)
    ys = rng.uniform(-20, 210, 40)
    ch, off, side = geo.locate_many(line, xs, ys)
    for i in range(len(xs)):
        c1, o1, s1 = geo.locate(line, Point(xs[i], ys[i]))
        assert ch[i] == pytest.approx(c1, abs=1e-6)
        assert off[i] == pytest.approx(o1, abs=1e-6)
        assert side[i] == s1


def test_points_at_matches_point_at() -> None:
    line = wiggly_line()
    ch = np.array([5.0, 60.0, 130.0, 250.0])
    pts = geo.points_at(line, ch, 2.5)
    for i, c in enumerate(ch):
        p = geo.point_at(line, float(c), 2.5)
        assert pts[i, 0] == pytest.approx(p.x, abs=1e-9)
        assert pts[i, 1] == pytest.approx(p.y, abs=1e-9)


# ---- bearings and angles ---------------------------------------------------------------------
@pytest.mark.parametrize(
    ("coords", "expected"),
    [
        ([(0, 0), (0, 10)], 0.0),
        ([(0, 0), (10, 0)], 90.0),
        ([(0, 0), (0, -10)], 180.0),
        ([(0, 0), (-10, 0)], 270.0),
    ],
)
def test_bearing(coords: list[tuple[float, float]], expected: float) -> None:
    assert geo.bearing_deg(LineString(coords), 5.0) == pytest.approx(expected)


def test_angle_diff() -> None:
    assert geo.angle_diff_deg(10, 350) == pytest.approx(20)
    assert geo.angle_diff_deg(350, 10) == pytest.approx(-20)
    assert geo.angle_diff_deg(180, 0) == 180.0
    assert geo.angle_diff_deg(0, 180) == 180.0
    assert geo.angle_diff_deg(90, 90) == 0.0


# ---- resample / substring ---------------------------------------------------------------------
def test_resample_spacing_and_endpoints() -> None:
    line = LineString([(0, 0), (103, 0)])
    pts = geo.resample(line, 5.0)
    assert pts[0].tolist() == [0.0, 0.0] and pts[-1].tolist() == [103.0, 0.0]
    steps = np.diff(pts[:, 0])
    assert np.allclose(steps[:-1], 5.0) and steps[-1] == pytest.approx(3.0)
    assert len(pts) == 22


def test_resample_exact_multiple_and_short_line() -> None:
    assert len(geo.resample(LineString([(0, 0), (100, 0)]), 5.0)) == 21
    short = geo.resample(LineString([(0, 0), (2, 0)]), 5.0)
    assert short.tolist() == [[0.0, 0.0], [2.0, 0.0]]
    with pytest.raises(ValueError):
        geo.resample(LineString([(0, 0), (1, 0)]), 0)


def test_substring() -> None:
    line = LineString([(0, 0), (100, 0)])
    sub = geo.substring(line, 20, 50)
    assert sub.length == pytest.approx(30)
    assert geo.substring(line, -5, 500).length == pytest.approx(100)
    assert geo.substring(line, 10, 10).length == 0.0


# ---- curvature --------------------------------------------------------------------------------
@pytest.mark.parametrize("radius", [100.0, 300.0, 800.0])
@pytest.mark.parametrize("window", [25.0, 50.0])
def test_arc_radius_within_5_percent(radius: float, window: float) -> None:
    pts = arc_points(radius, length=max(250.0, 3 * window))
    r = geo.curvature_radius(pts, window)
    interior = r[~np.isnan(r)][2:-2]
    assert np.all(np.abs(interior - radius) / radius < 0.05)


def test_straight_line_is_infinite_radius() -> None:
    pts = np.column_stack([np.arange(0, 200, 5.0), np.zeros(40)])
    r = geo.curvature_radius(pts, 50.0)
    assert np.all(np.isinf(r[~np.isnan(r)]))
    diag = np.column_stack([np.arange(0, 200, 5.0), np.arange(0, 200, 5.0) * 0.4])
    assert np.all(np.isinf(geo.curvature_radius(diag, 50.0)[3:-3]))


def test_straight_then_arc_profile() -> None:
    """Radius is inf on the tangent and close to R inside the arc (PLAN §8.7)."""
    radius = 150.0
    straight = np.column_stack([np.arange(-100, 0, 5.0), np.zeros(20)])
    arc = arc_points(radius, length=150.0)
    pts = np.vstack([straight, arc])
    r = geo.curvature_radius(pts, 25.0)
    assert np.all(np.isinf(r[3:15]))  # well inside the straight
    mid = r[20 + 8 : 20 + 24]  # well inside the arc
    assert np.all(np.abs(mid - radius) / radius < 0.05)


def test_curvature_ends_and_degenerate_inputs() -> None:
    assert np.all(np.isnan(geo.curvature_radius(np.zeros((2, 2)), 25.0)))
    r = geo.curvature_radius(arc_points(200.0), 25.0)
    assert not np.isnan(r[0]) and not np.isnan(r[-1])  # truncated windows still fit
    with pytest.raises(ValueError):
        geo.curvature_radius(np.zeros((5, 3)), 25.0)
    with pytest.raises(ValueError):
        geo.curvature_radius(np.zeros((5, 2)), 0)


def test_noisy_arc_is_reasonable() -> None:
    rng = np.random.default_rng(3)
    pts = arc_points(100.0, length=250.0) + rng.normal(0, 0.05, (51, 2))
    r = geo.curvature_radius(pts, 50.0)
    assert np.nanmedian(r[5:-5]) == pytest.approx(100.0, rel=0.1)


# ---- camera frame -----------------------------------------------------------------------------
def test_camera_to_world_headings() -> None:
    e, n = geo.camera_to_world_offset(0.0, 10.0, 0.0)  # facing north
    assert (e, n) == (pytest.approx(0, abs=1e-12), pytest.approx(10))
    e, n = geo.camera_to_world_offset(2.0, 10.0, 0.0)  # 2 m to the right = east
    assert (e, n) == (pytest.approx(2), pytest.approx(10))
    e, n = geo.camera_to_world_offset(0.0, 10.0, 90.0)  # facing east
    assert (e, n) == (pytest.approx(10), pytest.approx(0, abs=1e-9))
    e, n = geo.camera_to_world_offset(2.0, 10.0, 90.0)  # right of east-facing = south
    assert (e, n) == (pytest.approx(10), pytest.approx(-2))
    # heading west: forward is -east, right is north (PLAN D2: roads heading west)
    e, n = geo.camera_to_world_offset(2.0, 10.0, 270.0)
    assert (e, n) == (pytest.approx(-10), pytest.approx(2))


def test_camera_offset_consistent_with_point_at() -> None:
    """A point 10 m ahead and 2 m right of a camera on a bearing line matches ``point_at``."""
    line = LineString([(0, 0), (100, 0)])  # east
    cam = geo.point_at(line, 20.0)
    de, dn = geo.camera_to_world_offset(2.0, 10.0, geo.bearing_deg(line, 20.0))
    target = Point(cam.x + de, cam.y + dn)
    ch, off, side = geo.locate(line, target)
    assert ch == pytest.approx(30.0) and off == pytest.approx(2.0) and side == 1
    assert math.isclose(geo.point_at(line, 30.0, 2.0).y, target.y, abs_tol=1e-9)


def test_tangent_is_unit_and_follows_direction() -> None:
    line = LineString([(0, 0), (100, 0), (100, 100)])
    assert geo.tangent(line, 50.0) == pytest.approx((1.0, 0.0))
    assert geo.tangent(line, 150.0) == pytest.approx((0.0, 1.0))
    assert geo.tangent(line, -10.0) == pytest.approx((1.0, 0.0))  # clamped
    tx, ty = geo.tangent(wiggly_line(), 120.0)
    assert math.hypot(tx, ty) == pytest.approx(1.0)
