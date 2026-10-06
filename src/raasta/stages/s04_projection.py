"""S04 ground projection (PLAN §8.4, ADR-003, ADR-005; task D2).

Turns each detection box (pixels) into a position on the road (chainage, offset, side) and, for
ground objects, a footprint (along, across, area) using a flat-road pinhole model.

Ground objects (all pavement classes and faded markings) are inverted exactly as rectangles aligned
with the camera axes (ADR-003). Upright assets (signs, barriers, delineators) use the bottom-centre
of the box. Camera height is a prior, so extent bounds scale with the camera height bounds
(depth and lateral distances scale with ``h``, areas with ``h**2``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import ClassVar

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import LineString

from raasta.core import geo
from raasta.core.config import Config
from raasta.core.contracts import columns
from raasta.core.stage import RunContext, Stage

GROUND_B_CLASSES = frozenset({"marking_faded"})
MIN_ROWS_BELOW_HORIZON_PX = 1.0


def ground_classes(cfg: Config) -> frozenset[str]:
    """Classes treated as rectangles on the road surface."""
    return frozenset(cfg.taxonomy.model_a.classes) | GROUND_B_CLASSES


def centreline_metric(centreline: gpd.GeoDataFrame) -> tuple[LineString, pyproj.CRS]:
    """The centreline as a LineString in its metric CRS, and that CRS."""
    lon, lat = np.asarray(centreline.geometry.iloc[0].coords, dtype=float).T
    crs = geo.metric_crs(float(lon[0]), float(lat[0]))
    x, y = geo.lonlat_to_xy(crs, lon, lat)
    return LineString(np.column_stack([x, y])), crs


def project_detections(
    det: pd.DataFrame,
    images: pd.DataFrame,
    line: LineString,
    crs: pyproj.CRS,
    cfg: Config,
    *,
    horizon_rows: Mapping[str, float] | None = None,
    horizon_sd_px: float = 0.0,
) -> pd.DataFrame:
    """Project detections onto the road; returns a frame with the ``projections`` columns.

    ``horizon_rows`` optionally maps ``sequence_id`` to the image row of the horizon (vanishing
    point); the default is the principal point row ``cy`` (zero pitch). ``horizon_sd_px`` widens the extent bounds:
    depth scales with ``1 / (row - horizon)``, so a horizon that is off by ``sd`` rows changes it by that factor.
    """
    pc = cfg.pipeline.projection
    h = pc.camera_height.nominal_m.value
    h_lo, h_hi = pc.camera_height.lo_m.value, pc.camera_height.hi_m.value
    ground = ground_classes(cfg)

    cam_cols = [
        "image_id",
        "sequence_id",
        "lon",
        "lat",
        "heading_deg",
        "fx",
        "fy",
        "cx",
        "cy",
        "width",
        "height",
    ]
    d = det[["det_id", "image_id", "class_name", "x1", "y1", "x2", "y2"]].merge(
        images[cam_cols], on="image_id", how="left"
    )
    n = len(d)
    known = d["lon"].notna().to_numpy()

    # intrinsics with fallbacks (PLAN §8.2): default horizontal field of view
    w = d["width"].to_numpy(dtype=float)
    hh = d["height"].to_numpy(dtype=float)
    f_default = w / (2.0 * math.tan(math.radians(pc.default_hfov_deg.value) / 2.0))
    fx = np.where(d["fx"].notna(), d["fx"].to_numpy(dtype=float), f_default)
    fy = np.where(d["fy"].notna(), d["fy"].to_numpy(dtype=float), fx)
    cx = np.where(d["cx"].notna(), d["cx"].to_numpy(dtype=float), w / 2.0)
    cy = np.where(d["cy"].notna(), d["cy"].to_numpy(dtype=float), hh / 2.0)
    v_h = cy.copy()
    if horizon_rows:
        seq = d["sequence_id"].to_numpy()
        for sid, row in horizon_rows.items():
            v_h = np.where(seq == sid, row, v_h)

    u1, v1, u2, v2 = (d[c].to_numpy(dtype=float) for c in ("x1", "y1", "x2", "y2"))
    is_ground = d["class_name"].isin(ground).to_numpy()
    is_sign = (d["class_name"] == "traffic_sign").to_numpy()
    heading = d["heading_deg"].to_numpy(dtype=float)
    has_heading = ~np.isnan(heading)

    # Ground boxes reaching past the far limit are cut at the row where depth equals z_max: the part within range is
    # measured (a long crack is counted where it is near, and its far part again from a later frame).
    v_far = v_h + fy * h / pc.z_max_m
    cut = is_ground & (v2 > v_far + MIN_ROWS_BELOW_HORIZON_PX) & (v1 < v_far)
    v1 = np.where(cut, v_far, v1)
    # Likewise at the near limit: a box running off the bottom of a wide-angle frame is measured from z_min out.
    v_near = v_h + fy * h / pc.z_min_m
    cut_near = is_ground & (v2 > v_near) & (v1 < v_near)
    v2 = np.where(cut_near, v_near, v2)
    cut = cut | cut_near
    with np.errstate(divide="ignore", invalid="ignore"):
        dv_bottom = v2 - v_h
        dv_top = v1 - v_h
        zn = np.where(dv_bottom > MIN_ROWS_BELOW_HORIZON_PX, fy * h / dv_bottom, np.nan)
        zf = np.where(dv_top > MIN_ROWS_BELOW_HORIZON_PX, fy * h / dv_top, np.inf)
        # ground rectangle: lateral edges from near or far edge depending on the side of the axis
        right_of_axis = u1 >= cx
        left_of_axis = (~right_of_axis) & (u2 <= cx)
        x1 = np.where(right_of_axis, (u1 - cx) * zf / fx, (u1 - cx) * zn / fx)
        x2 = np.where(left_of_axis, (u2 - cx) * zf / fx, (u2 - cx) * zn / fx)
        zf_pos = np.where(np.isfinite(zf), zf, zn)
        x_mid_ground = (x1 + x2) / 2.0
        z_mid_ground = (zn + zf_pos) / 2.0
        # upright asset: base at the bottom row. A sign whose box stays above the horizon (a panel on a pole) is
        # placed by its apparent size instead: depth = fx * panel width / box width.
        by_size = is_sign & ~(dv_bottom > MIN_ROWS_BELOW_HORIZON_PX)
        z_size = fx * pc.sign_panel_width_m.value / np.maximum(u2 - u1, 1.0)
        zn = np.where(by_size, z_size, zn)
        x_mid_up = ((u1 + u2) / 2.0 - cx) * zn / fx
        x_mid = np.where(is_ground, x_mid_ground, x_mid_up)
        z_mid = np.where(is_ground, z_mid_ground, zn)
        along = np.where(is_ground & np.isfinite(zf), zf - zn, np.nan)
        # exact for a rectangle on the ground; a diagonal shape (a box that is not a ground rectangle's image)
        # can give a negative width, floored at zero instead of subtracting area
        across = np.where(is_ground, np.maximum(x2 - x1, 0.0), np.nan)

    ellipse = np.where(d["class_name"].to_numpy() == "pothole", pc.pothole_ellipse_factor, 1.0)
    area = along * across * ellipse
    range_m = zn

    # validity and reasons (first matching reason wins)
    reason = np.full(n, None, dtype=object)

    def mark(mask: np.ndarray, text: str) -> None:
        nonlocal reason
        reason = np.where(mask & pd.isna(reason), text, reason)

    z_max = np.where(is_ground, pc.z_max_m, pc.z_max_asset_m)
    z_far = np.where(is_ground, zf, zn)
    mark(~known, "unknown_image")
    mark(known & ~has_heading, "no_heading")
    mark(np.isnan(zn), "above_horizon")
    mark(is_ground & ~np.isfinite(zf), "above_horizon")
    mark(
        np.isfinite(zn) & (zn < pc.z_min_m - 1e-6), "too_near"
    )  # trimmed boxes sit exactly at z_min
    mark(
        by_size & np.isfinite(z_far) & (z_far > z_max), "too_far_by_size"
    )  # rough: S05 does not use these
    mark(np.isfinite(z_far) & (z_far > z_max), "too_far")
    valid = pd.isna(reason)

    # world position
    cam_x, cam_y = geo.lonlat_to_xy(
        crs,
        np.nan_to_num(d["lon"].to_numpy(dtype=float)),
        np.nan_to_num(d["lat"].to_numpy(dtype=float)),
    )
    hr = np.radians(np.nan_to_num(heading))
    de = z_mid * np.sin(hr) + x_mid * np.cos(hr)
    dn = z_mid * np.cos(hr) - x_mid * np.sin(hr)
    px, py = cam_x + de, cam_y + dn
    computable = known & has_heading & np.isfinite(z_mid) & np.isfinite(x_mid)
    chainage = np.full(n, np.nan)
    offset = np.full(n, np.nan)
    side_i = np.zeros(n, dtype=np.int64)
    lon_o = np.full(n, np.nan)
    lat_o = np.full(n, np.nan)
    if computable.any():
        c, o, s = geo.locate_many(line, px[computable], py[computable])
        chainage[computable], offset[computable], side_i[computable] = c, o, s
        lo_, la_ = geo.xy_to_lonlat(crs, px[computable], py[computable])
        lon_o[computable], lat_o[computable] = lo_, la_
    side = np.where(side_i < 0, "L", np.where(side_i > 0, "R", "C")).astype(object)
    side[~computable] = None

    def nullable(a: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(a) & computable, a, np.nan)

    area_ok = nullable(np.where(is_ground, area, np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        rows_below = np.maximum(dv_bottom, MIN_ROWS_BELOW_HORIZON_PX)
        k_lo = rows_below / (rows_below + horizon_sd_px)
        # a horizon closer than sd rows to the box puts no useful upper limit on depth: cap at 4x the extent
        k_hi = np.where(
            rows_below > 2.0 * horizon_sd_px, rows_below / (rows_below - horizon_sd_px), 2.0
        )
    out = pd.DataFrame(
        {
            "det_id": d["det_id"].to_numpy(),
            "ground_x_m": nullable(x_mid),
            "ground_z_m": nullable(z_mid),
            "lon": lon_o,
            "lat": lat_o,
            "chainage_m": chainage,
            "offset_m": offset,
            "side": side,
            "extent_m2": area_ok,
            "extent_lo_m2": area_ok * (h_lo / h) ** 2 * k_lo**2,
            "extent_hi_m2": area_ok * (h_hi / h) ** 2 * k_hi**2,
            "along_m": nullable(along),
            "across_m": nullable(across),
            "range_m": nullable(range_m),
            "valid": valid & computable,
            "reason": reason,
            "truncated": cut & valid & computable,
            "calibration_ratio": np.nan,  # lane-width calibration needs lane detections (real data)
        }
    )
    return out[[c.name for c in columns("projections")]]


def horizon_for(ctx: RunContext, images: pd.DataFrame) -> tuple[dict[str, float] | None, float]:
    """Horizon row per sequence: the corridor's measured value, else the automatic estimate, else none (fixture)."""
    cam = ctx.corridor.camera
    seqs = sorted(images["sequence_id"].dropna().unique())
    if cam is not None and cam.horizon_row is not None:
        h_img = images.groupby("sequence_id")["height"].median()
        return {
            s: cam.horizon_row * float(h_img[s]) / cam.frame_size[1] for s in seqs
        }, cam.horizon_sd_px
    if ctx.corridor.imagery == "fixture":
        return None, 0.0
    from raasta.camera import horizon_row

    out: dict[str, float] = {}
    for s in seqs:
        paths = images.loc[
            (images["sequence_id"] == s) & (images["local_path"] != ""), "local_path"
        ].tolist()
        row, n = horizon_row(paths)
        ctx.log.info("sequence %s: automatic horizon %s from %d frames", s, row, n)
        if row is not None:
            out[s] = row
    return out or None, 40.0  # the automatic estimate is biased by 20-50 px on NH-48 (ADR-015)


class Projection(Stage):
    id: ClassVar[str] = "S04"
    name: ClassVar[str] = "projection"
    inputs: ClassVar[tuple[str, ...]] = ("images", "detections", "centreline")
    outputs: ClassVar[tuple[str, ...]] = ("projections",)
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline", "taxonomy", "corridors")
    code_modules: ClassVar[tuple[str, ...]] = ("raasta.camera",)

    def run(self, ctx: RunContext) -> None:
        images = ctx.read("images")
        det = ctx.read("detections")
        centreline = ctx.read("centreline")
        assert isinstance(centreline, gpd.GeoDataFrame)
        line, crs = centreline_metric(centreline)
        horizons, sd = horizon_for(ctx, images)
        proj = project_detections(
            det, images, line, crs, ctx.cfg, horizon_rows=horizons, horizon_sd_px=sd
        )
        n_invalid = int((~proj["valid"]).sum())
        if n_invalid:
            ctx.log.info("%d of %d projections are flagged invalid", n_invalid, len(proj))
        ctx.write("projections", proj)
