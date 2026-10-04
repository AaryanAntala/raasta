"""Geometry utilities: metric CRS, linear referencing, resampling, curvature (PLAN §8.4, §8.7).

Conventions
-----------
* Lines passed to ``locate`` / ``point_at`` / ``resample`` are in a **metric** CRS (use
  ``metric_crs`` for the corridor, e.g. UTM). Files store EPSG:4326; compute in metres.
* Chainage is the distance along the line from its start, in the direction of the line.
* ``side`` is relative to the direction of increasing chainage: ``-1`` = left, ``+1`` = right,
  ``0`` = on the line. ``offset`` from ``locate`` is the **unsigned** distance to the line;
  ``point_at`` takes a **signed** offset where positive means right of the direction of travel.
* Bearings are compass degrees (0 = north, clockwise), valid when y points north (UTM).
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from shapely.geometry import LineString, Point
from shapely.ops import substring as _substring

FloatArray = NDArray[np.float64]

#: Radii at or above this are reported as ``inf`` (treated as straight).
STRAIGHT_RADIUS_M = 1.0e5
_ON_LINE_EPS = 1e-9
_TANGENT_EPS_M = 0.05


# --------------------------------------------------------------------------------------------
# coordinate systems
# --------------------------------------------------------------------------------------------
def metric_crs(lon: float, lat: float) -> pyproj.CRS:
    """UTM CRS (WGS84) for a longitude/latitude."""
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        raise ValueError(f"invalid lon/lat: {lon}, {lat}")
    zone = int((lon + 180.0) // 6.0) + 1
    zone = min(max(zone, 1), 60)
    epsg = (32600 if lat >= 0 else 32700) + zone
    return pyproj.CRS.from_epsg(epsg)


@functools.cache
def _transformer(src: str, dst: str) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(src, dst, always_xy=True)


def lonlat_to_xy(
    crs: pyproj.CRS, lon: FloatArray | float, lat: FloatArray | float
) -> tuple[FloatArray, FloatArray]:
    """WGS84 lon/lat to metric x/y (accepts scalars or arrays)."""
    x, y = _transformer("EPSG:4326", crs.to_string()).transform(lon, lat)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def xy_to_lonlat(
    crs: pyproj.CRS, x: FloatArray | float, y: FloatArray | float
) -> tuple[FloatArray, FloatArray]:
    """Metric x/y to WGS84 lon/lat."""
    lon, lat = _transformer(crs.to_string(), "EPSG:4326").transform(x, y)
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)


# --------------------------------------------------------------------------------------------
# linear referencing
# --------------------------------------------------------------------------------------------
def _tangent(line: LineString, chainage_m: float) -> tuple[float, float]:
    """Unit tangent (dx, dy) of ``line`` at a chainage."""
    length = line.length
    c0 = max(0.0, chainage_m - _TANGENT_EPS_M)
    c1 = min(length, chainage_m + _TANGENT_EPS_M)
    if c1 <= c0:
        c0, c1 = max(0.0, length - 2 * _TANGENT_EPS_M), length
    p0 = line.interpolate(c0)
    p1 = line.interpolate(c1)
    dx, dy = p1.x - p0.x, p1.y - p0.y
    norm = math.hypot(dx, dy)
    if norm == 0.0:
        raise ValueError("degenerate line: zero-length tangent")
    return dx / norm, dy / norm


def tangent(line: LineString, chainage_m: float) -> tuple[float, float]:
    """Unit tangent ``(dx, dy)`` of the line at a chainage (clamped to the line)."""
    return _tangent(line, min(max(chainage_m, 0.0), line.length))


def locate(line: LineString, pt: Point) -> tuple[float, float, int]:
    """Project ``pt`` onto ``line``: ``(chainage_m, offset_m, side)`` (offset unsigned)."""
    chainage = float(line.project(pt))
    base = line.interpolate(chainage)
    dx, dy = pt.x - base.x, pt.y - base.y
    offset = math.hypot(dx, dy)
    if offset < _ON_LINE_EPS:
        return chainage, 0.0, 0
    tx, ty = _tangent(line, chainage)
    cross = tx * dy - ty * dx  # > 0: point is to the left of the direction of travel
    return chainage, offset, (-1 if cross > 0 else 1)


def locate_many(
    line: LineString, x: FloatArray, y: FloatArray
) -> tuple[FloatArray, FloatArray, NDArray[np.int64]]:
    """Vectorised ``locate`` for arrays of x/y: ``(chainage, offset, side)``."""
    pts = shapely.points(np.column_stack([x, y]))
    chainage = np.asarray(shapely.line_locate_point(line, pts), dtype=np.float64)
    base = shapely.line_interpolate_point(line, chainage)
    bx, by = shapely.get_x(base), shapely.get_y(base)
    dx, dy = np.asarray(x) - bx, np.asarray(y) - by
    offset = np.hypot(dx, dy)
    tx, ty = _tangents(line, chainage)
    cross = tx * dy - ty * dx
    side = np.where(offset < _ON_LINE_EPS, 0, np.where(cross > 0, -1, 1)).astype(np.int64)
    return chainage, offset, side


def _tangents(line: LineString, chainage: FloatArray) -> tuple[FloatArray, FloatArray]:
    length = line.length
    c0 = np.clip(chainage - _TANGENT_EPS_M, 0.0, length)
    c1 = np.clip(chainage + _TANGENT_EPS_M, 0.0, length)
    short = c1 <= c0
    c0 = np.where(short, max(0.0, length - 2 * _TANGENT_EPS_M), c0)
    c1 = np.where(short, length, c1)
    p0 = shapely.line_interpolate_point(line, c0)
    p1 = shapely.line_interpolate_point(line, c1)
    dx = shapely.get_x(p1) - shapely.get_x(p0)
    dy = shapely.get_y(p1) - shapely.get_y(p0)
    norm = np.hypot(dx, dy)
    return dx / norm, dy / norm


def point_at(line: LineString, chainage_m: float, offset_m: float = 0.0) -> Point:
    """Point at ``chainage_m`` along ``line``, shifted ``offset_m`` sideways (positive = right)."""
    chainage_m = min(max(chainage_m, 0.0), line.length)
    base = line.interpolate(chainage_m)
    if offset_m == 0.0:
        return Point(base.x, base.y)
    tx, ty = _tangent(line, chainage_m)
    # right-hand normal of (tx, ty) is (ty, -tx)
    return Point(base.x + ty * offset_m, base.y - tx * offset_m)


def points_at(
    line: LineString, chainage: FloatArray, offset: FloatArray | float = 0.0
) -> FloatArray:
    """Vectorised ``point_at``: array of shape (n, 2)."""
    ch = np.clip(np.asarray(chainage, dtype=np.float64), 0.0, line.length)
    base = shapely.line_interpolate_point(line, ch)
    tx, ty = _tangents(line, ch)
    off = np.broadcast_to(np.asarray(offset, dtype=np.float64), ch.shape)
    return np.column_stack([shapely.get_x(base) + ty * off, shapely.get_y(base) - tx * off]).astype(
        np.float64
    )


def bearing_deg(line: LineString, chainage_m: float) -> float:
    """Compass bearing of the line at a chainage (0 = north, 90 = east)."""
    tx, ty = _tangent(line, min(max(chainage_m, 0.0), line.length))
    return math.degrees(math.atan2(tx, ty)) % 360.0


def bearings_deg(line: LineString, chainage_m: FloatArray) -> FloatArray:
    """Compass bearing of the line (0 = north, 90 = east) at each chainage."""
    tx, ty = _tangents(line, np.clip(np.asarray(chainage_m, dtype=np.float64), 0.0, line.length))
    return np.asarray(np.degrees(np.arctan2(tx, ty)) % 360.0)


def angle_diff_deg(a: float, b: float) -> float:
    """Smallest signed difference ``a - b`` in degrees, in (-180, 180]."""
    d = (a - b + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def substring(line: LineString, start_m: float, end_m: float) -> LineString:
    """The part of ``line`` between two chainages (clamped to the line)."""
    s = min(max(start_m, 0.0), line.length)
    e = min(max(end_m, 0.0), line.length)
    sub = _substring(line, s, e)
    if isinstance(sub, Point):
        return LineString([sub, sub])
    return sub


def resample(line: LineString, step_m: float) -> FloatArray:
    """Points every ``step_m`` along the line, always including the start and the end."""
    if step_m <= 0:
        raise ValueError("step_m must be > 0")
    length = line.length
    chainages = np.arange(0.0, length, step_m)
    if len(chainages) == 0 or length - chainages[-1] > 1e-9:
        chainages = np.append(chainages, length)
    pts = shapely.line_interpolate_point(line, chainages)
    return np.column_stack([shapely.get_x(pts), shapely.get_y(pts)]).astype(np.float64)


# --------------------------------------------------------------------------------------------
# curvature
# --------------------------------------------------------------------------------------------
def _fit_circle_radius(pts: FloatArray) -> float:
    """Kasa algebraic circle fit; returns the radius (``inf`` for nearly straight points)."""
    centred = pts - pts.mean(axis=0)
    # Collinearity guard: a least-squares circle through (nearly) collinear points is ill-posed.
    # Use the largest deviation from the best-fit line (smallest principal axis) to estimate the
    # implied radius R ~ L^2 / (8 d) and call it straight above STRAIGHT_RADIUS_M.
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    along = centred @ vt[0]
    across = centred @ vt[1]
    extent = float(along.max() - along.min())
    deviation = float(np.abs(across).max())
    if deviation < 1e-12 or extent**2 / (8.0 * deviation) >= STRAIGHT_RADIUS_M:
        return math.inf
    x, y = centred[:, 0], centred[:, 1]
    a = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    b = x**2 + y**2
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return math.inf
    cx, cy, c = sol
    r2 = c + cx**2 + cy**2
    if r2 <= 0 or not np.isfinite(r2):
        return math.inf
    r = math.sqrt(r2)
    return math.inf if r >= STRAIGHT_RADIUS_M else r


def curvature_radius(xy: FloatArray, window_m: float) -> FloatArray:
    """Local radius of curvature at each point of a polyline (metres).

    ``xy`` are points (n, 2) in a metric CRS, ideally equally spaced (see ``resample``). For each
    point a circle is fitted to the points within ``window_m / 2`` (arc length) on either side
    (windows are truncated at the ends). Returns ``inf`` for straight stretches and ``nan`` where
    fewer than 3 points are available.
    """
    pts = np.asarray(xy, dtype=np.float64)
    n = len(pts)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("xy must have shape (n, 2)")
    if window_m <= 0:
        raise ValueError("window_m must be > 0")
    out = np.full(n, np.nan)
    if n < 3:
        return out
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    half = window_m / 2.0
    for i in range(n):
        idx = np.nonzero(np.abs(s - s[i]) <= half + 1e-9)[0]
        if len(idx) >= 3:
            out[i] = _fit_circle_radius(pts[idx])
    return out


# --------------------------------------------------------------------------------------------
# camera frame
# --------------------------------------------------------------------------------------------
def camera_to_world_offset(
    x_right_m: float, z_forward_m: float, heading_deg: float
) -> tuple[float, float]:
    """Rotate a camera-frame ground offset into world (east, north) metres.

    ``z_forward_m`` is distance ahead, ``x_right_m`` is distance to the right of the optical axis,
    ``heading_deg`` is the compass bearing of the camera (0 = north). Returns ``(d_east, d_north)``.
    """
    h = math.radians(heading_deg)
    east = z_forward_m * math.sin(h) + x_right_m * math.cos(h)
    north = z_forward_m * math.cos(h) - x_right_m * math.sin(h)
    return east, north
