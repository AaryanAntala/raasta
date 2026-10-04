"""S07 segments and image coverage (PLAN §8.5; task D4).

Cuts the centreline into fixed-length segments (default 100 m), measures how much of each
segment's carriageway was actually imaged (union of the ground footprints of all kept images
between ``z_min`` and ``z_max`` ahead of the camera) and flags segments below
``coverage_min_frac`` as not assessable.
"""

from __future__ import annotations

import json
import math
from typing import ClassVar

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.geometry import LineString, Polygon

from raasta.core import geo
from raasta.core.config import Config
from raasta.core.contracts import CRS_WGS84, columns
from raasta.core.stage import RunContext, Stage
from raasta.stages.s04_projection import centreline_metric


def image_footprints(images: pd.DataFrame, crs: pyproj.CRS, cfg: Config) -> list[Polygon]:
    """Ground trapezoid seen by each image between ``z_min`` and ``z_max`` (metric CRS)."""
    pc = cfg.pipeline.projection
    f_default_hfov = math.radians(pc.default_hfov_deg.value) / 2.0
    out: list[Polygon] = []
    x, y = geo.lonlat_to_xy(crs, images["lon"].to_numpy(float), images["lat"].to_numpy(float))
    for i, row in enumerate(images.itertuples(index=False)):
        if row.heading_deg is None or pd.isna(row.heading_deg):
            continue
        w = float(row.width)
        fx = float(row.fx) if pd.notna(row.fx) else w / (2.0 * math.tan(f_default_hfov))
        cx = float(row.cx) if pd.notna(row.cx) else w / 2.0
        hr = math.radians(float(row.heading_deg))
        fwd = (math.sin(hr), math.cos(hr))
        right = (math.cos(hr), -math.sin(hr))
        pts = []
        for z, xs in (
            (pc.z_min_m, -cx * pc.z_min_m / fx),
            (pc.z_min_m, (w - cx) * pc.z_min_m / fx),
            (pc.z_max_m, (w - cx) * pc.z_max_m / fx),
            (pc.z_max_m, -cx * pc.z_max_m / fx),
        ):
            pts.append(
                (
                    float(x[i]) + z * fwd[0] + xs * right[0],
                    float(y[i]) + z * fwd[1] + xs * right[1],
                )
            )
        out.append(Polygon(pts))
    return out


def width_between(profile: str | None, default: float, s0: float, s1: float) -> float:
    """Length-weighted carriageway width over ``[s0, s1]`` from a ``width_profile`` JSON (else ``default``)."""
    if not profile or s1 <= s0:
        return default
    covered = total = 0.0
    for a, b, w in json.loads(profile):
        overlap = max(0.0, min(b, s1) - max(a, s0))
        covered += overlap
        total += overlap * w
    # a stretch the profile does not reach (rounding at the end of the road) takes the default width
    return (total + (s1 - s0 - covered) * default) / (s1 - s0)


def build_segments(
    centreline: gpd.GeoDataFrame, images: pd.DataFrame, qc: pd.DataFrame, cfg: Config
) -> gpd.GeoDataFrame:
    line, crs = centreline_metric(centreline)
    default_width = float(centreline["carriageway_width_m"].iloc[0])
    profile = centreline["width_profile"].iloc[0] if "width_profile" in centreline else None
    seg_len = cfg.pipeline.segment_length_m
    keep = set(qc.loc[qc["keep"], "image_id"])
    used = images[images["image_id"].isin(keep)]
    footprints = shapely.union_all(image_footprints(used, crs, cfg)) if len(used) else None

    rows: list[dict[str, object]] = []
    geoms: list[LineString] = []
    n_seg = math.ceil(line.length / seg_len - 1e-9)
    for k in range(n_seg):
        s0 = k * seg_len
        s1 = min((k + 1) * seg_len, line.length)
        if s1 - s0 < 1e-6:
            continue
        piece = geo.substring(line, s0, s1)
        width = width_between(profile if isinstance(profile, str) else None, default_width, s0, s1)
        band = piece.buffer(width / 2.0, cap_style="flat")
        imaged = 0.0 if footprints is None else float(band.intersection(footprints).area)
        area = float(band.area)
        cov = min(1.0, imaged / area) if area > 0 else 0.0
        rows.append(
            {
                "segment_id": f"seg_{round(s0):05d}",
                "ch_start_m": s0,
                "ch_end_m": s1,
                "area_m2": area,
                "imaged_area_m2": min(imaged, area),
                "coverage_frac": cov,
                "assessable": bool(cov >= cfg.pipeline.coverage_min_frac),
            }
        )
        coords = np.asarray(piece.coords)
        lon, lat = geo.xy_to_lonlat(crs, coords[:, 0], coords[:, 1])
        geoms.append(LineString(np.column_stack([lon, lat])))
    cols = [c.name for c in columns("segments")]
    return gpd.GeoDataFrame(pd.DataFrame(rows)[cols], geometry=geoms, crs=CRS_WGS84)


class Segments(Stage):
    id: ClassVar[str] = "S07"
    name: ClassVar[str] = "segments"
    inputs: ClassVar[tuple[str, ...]] = ("centreline", "images", "images_qc")
    outputs: ClassVar[tuple[str, ...]] = ("segments",)
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline",)

    def run(self, ctx: RunContext) -> None:
        centreline = ctx.read("centreline")
        assert isinstance(centreline, gpd.GeoDataFrame)
        seg = build_segments(centreline, ctx.read("images"), ctx.read("images_qc"), ctx.cfg)
        blind = int((~seg["assessable"]).sum())
        if blind:
            ctx.log.info(
                "%d of %d segments are not assessable (low image coverage)", blind, len(seg)
            )
        ctx.write("segments", seg)
