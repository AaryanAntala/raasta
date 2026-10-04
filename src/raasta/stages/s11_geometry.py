"""S11 geometry features from the centreline and OSM (PLAN §8.7; task D7).

Curves come from the centreline alone: radius from a sliding circle fit on 5 m resampled points,
extent and direction from the heading profile. Reverse bends are opposite curves separated by a
tangent shorter than the IRC:67 limit. Junctions, schools, bridges, water and level crossings come
from OSM (fixture mode: ``osm_features.json``; real mode: ``sources/osm.py``).

Safe speed ``V_safe = sqrt(127 * R * (e + f))`` uses provisional ``e`` and ``f`` (Appendix B item 2).
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from typing import Any, ClassVar

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from raasta.core import geo
from raasta.core.config import Config
from raasta.core.contracts import CRS_WGS84, columns
from raasta.core.stage import RunContext, Stage
from raasta.stages._fixture_source import fixture_cache_key, fixture_dir, is_fixture
from raasta.stages._osm_source import load_osm, osm_cache_key
from raasta.stages.s04_projection import centreline_metric

#: A curve starts/ends where the heading has changed by this share of its total deflection.
HEADING_EDGE_FRACTION = 0.015
#: Curves turning less than this are kinks or digitising noise, not curves.
MIN_DEFLECTION_DEG = 5.0
#: Edge threshold is at least this many standard deviations of chord-heading noise.
HEADING_NOISE_SIGMAS = 3.0
#: Heading is sampled this many chords beyond a run when locating tangent-to-curve points.
HEADING_PAD_CHORDS = 4


def detect_curves(line: LineString, cfg: Config) -> list[dict[str, Any]]:
    """Curves along ``line`` (metric CRS): start/end chainage, radius, direction, deflection."""
    g = cfg.pipeline.geometry
    step = g.resample_step_m
    pts = geo.resample(line, step)
    n = len(pts)
    if n < 5:
        return []
    # Detect curves with the longer window (robust to digitising noise; it dilates the ends, which
    # the heading profile below trims back) and measure the radius with the shorter one.
    radius_window, detect_window = g.curvature_window_m
    radii = geo.curvature_radius(pts, radius_window)
    detect_radii = geo.curvature_radius(pts, detect_window)
    ch = np.minimum(np.arange(n) * step, line.length)
    thresh = g.curve_radius_max_m.value
    flagged = np.isfinite(detect_radii) & (detect_radii < thresh)

    # headings of consecutive chords (compass degrees, unwrapped) and their change from the start
    d = np.diff(pts, axis=0)
    heading = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))  # radians, 0 = north, clockwise positive
    # robust estimate of chord-heading noise (adjacent chords share a vertex: var(diff) = 3 var)
    dh = np.diff(heading)
    sigma_h = 1.4826 * float(np.median(np.abs(dh - np.median(dh)))) / math.sqrt(3.0)

    curves: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if not flagged[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flagged[j + 1]:
            j += 1
        # run over points i..j; locate tangent-to-curve points from the heading profile
        c0 = max(0, i - HEADING_PAD_CHORDS)
        c1 = min(len(heading) - 1, j + HEADING_PAD_CHORDS)
        seg = heading[c0 : c1 + 1] - heading[c0]
        total = float(seg[-1])
        i = j + 1
        if abs(total) < math.radians(MIN_DEFLECTION_DEG):
            continue  # a kink, not a curve
        edge = max(HEADING_EDGE_FRACTION * abs(total), HEADING_NOISE_SIGMAS * sigma_h)
        moved = np.abs(seg) > edge
        left_over = np.abs(total - seg) > edge
        first = int(np.argmax(moved))
        last = len(seg) - 1 - int(np.argmax(left_over[::-1]))
        start_idx = c0 + first  # chord index == vertex index of its start
        end_idx = c0 + last + 1
        start_m, end_m = float(ch[start_idx]), float(ch[min(end_idx, n - 1)])
        if end_m - start_m < 2 * step:
            continue
        # radius: median over points whose fitting window lies inside the curve
        half = radius_window / 2.0
        inner = (ch >= start_m + half) & (ch <= end_m - half) & np.isfinite(radii)
        if not inner.any():
            inner = (ch >= start_m) & (ch <= end_m) & np.isfinite(radii)
        radius = (
            float(np.median(radii[inner]))
            if inner.any()
            else float(np.nanmedian(radii[i - 1 : j + 1]))
        )
        deflection = abs(heading[min(end_idx, len(heading)) - 1] - heading[max(start_idx - 1, 0)])
        curves.append(
            {
                "ch_start_m": start_m,
                "ch_end_m": end_m,
                "radius_m": radius,
                "direction": "right" if total > 0 else "left",
                "deflection_deg": math.degrees(deflection),
            }
        )
    return curves


def _wgs(line: LineString, crs: Any, s0: float, s1: float) -> LineString:
    piece = geo.substring(line, s0, s1)
    xy = np.asarray(piece.coords)
    lon, lat = geo.xy_to_lonlat(crs, xy[:, 0], xy[:, 1])
    return LineString(np.column_stack([lon, lat]))


def build_features(
    centreline: gpd.GeoDataFrame, osm: dict[str, Any] | None, cfg: Config
) -> gpd.GeoDataFrame:
    line, crs = centreline_metric(centreline)
    g = cfg.pipeline.geometry
    rb_max = cfg.rules.tables.warrants.reverse_bend_max_tangent_m_plain.value
    diff_limit = cfg.rules.tables.warrants.curve_speed_diff_kmh.value
    way = (osm or {}).get("way", {})
    maxspeed = centreline["maxspeed_kmh"].iloc[0]
    hclass = str(centreline["highway_class"].iloc[0])
    v_app = float(maxspeed) if pd.notna(maxspeed) else float(g.design_speed_kmh[hclass].value)
    e_plus_f = g.superelevation_e.value + g.side_friction_f.value

    rows: list[dict[str, Any]] = []
    geoms: list[Any] = []

    def add(
        kind: str,
        idx: int,
        s0: float,
        s1: float,
        side: str | None,
        attrs: dict[str, Any],
        geom: Any,
    ) -> None:
        rows.append(
            {
                "feature_id": f"{kind}_{idx}",
                "type": kind,
                "ch_start_m": s0,
                "ch_end_m": s1,
                "side": side,
                "attrs": json.dumps(attrs, sort_keys=True),
            }
        )
        geoms.append(geom)

    curves = detect_curves(line, cfg)
    for k, c in enumerate(curves, start=1):
        v_safe = math.sqrt(127.0 * c["radius_m"] * e_plus_f)
        attrs = {
            "index": k,
            "radius_m": round(c["radius_m"], 2),
            "direction": c["direction"],
            "deflection_deg": round(c["deflection_deg"], 2),
            "v_safe_kmh": round(v_safe, 2),
            "v_app_kmh": v_app,
            "speed_diff_kmh": round(v_app - v_safe, 2),
            "warrants_curve_sign": bool(v_app - v_safe > diff_limit),
        }
        c["id"] = f"curve_{k}"
        add(
            "curve",
            k,
            c["ch_start_m"],
            c["ch_end_m"],
            None,
            attrs,
            _wgs(line, crs, c["ch_start_m"], c["ch_end_m"]),
        )

    rb = 0
    for a, b in pairwise(curves):
        tangent = b["ch_start_m"] - a["ch_end_m"]
        if a["direction"] != b["direction"] and tangent < rb_max:
            rb += 1
            add(
                "reverse_bend",
                rb,
                a["ch_start_m"],
                b["ch_end_m"],
                None,
                {"curves": [a["id"], b["id"]], "tangent_m": round(tangent, 2)},
                _wgs(line, crs, a["ch_start_m"], b["ch_end_m"]),
            )

    counts: dict[str, int] = {}
    for f in (osm or {}).get("features", []):
        kind = f["type"]
        lon, lat = f["lonlat"]
        x, y = geo.lonlat_to_xy(crs, lon, lat)
        ch, off, side = geo.locate(line, Point(float(x), float(y)))
        side_s = "L" if side < 0 else ("R" if side > 0 else None)
        if kind == "school" and off > g.school_buffer_m.value + 1e-6:
            continue
        if kind == "water" and off > g.water_clear_zone_m.value + 1e-6:
            continue
        counts[kind] = counts.get(kind, 0) + 1
        point = Point(lon, lat)
        if kind == "bridge":
            s0, s1 = float(f["ch_start_m"]), float(f["ch_end_m"])
            add(kind, counts[kind], s0, s1, None, {"way": way.get("id")}, _wgs(line, crs, s0, s1))
        elif kind == "junction":
            add(
                kind,
                counts[kind],
                ch,
                ch,
                side_s,
                {"junction_type": f.get("junction_type", "side_road")},
                point,
            )
        else:
            add(kind, counts[kind], ch, ch, side_s, {"offset_m": round(off, 2)}, point)

    cols = [c.name for c in columns("geometry_features")]
    frame = pd.DataFrame(rows, columns=cols)
    return gpd.GeoDataFrame(frame, geometry=geoms, crs=CRS_WGS84)


class GeometryFeatures(Stage):
    id: ClassVar[str] = "S11"
    name: ClassVar[str] = "geometry"
    inputs: ClassVar[tuple[str, ...]] = ("centreline",)
    outputs: ClassVar[tuple[str, ...]] = ("geometry_features",)
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline", "rules")

    def extra_cache_key(self, ctx: RunContext) -> str:
        return fixture_cache_key(("osm_features.json",)) if is_fixture(ctx) else osm_cache_key(ctx)

    def run(self, ctx: RunContext) -> None:
        centreline = ctx.read("centreline")
        assert isinstance(centreline, gpd.GeoDataFrame)
        if is_fixture(ctx):
            osm = json.loads((fixture_dir() / "osm_features.json").read_text(encoding="utf-8"))
        else:
            osm = load_osm(ctx).features
        ctx.write("geometry_features", build_features(centreline, osm, ctx.cfg))
