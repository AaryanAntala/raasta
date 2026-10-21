"""A straight test road and surveys of it, built as contract-valid tables (no pipeline run needed).

The "true" road runs east from (77.0 E, 28.45 N). A survey covers true chainage ``start``..``end``; its own
chainage starts at 0 at ``start`` (or at ``end`` when ``reverse``). Assets are placed by true chainage and by side
relative to eastward travel; a reversed survey sees them on the other side. ``lateral`` moves the survey's
centreline sideways (another OSM geometry of the same road, or a road alongside).
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from raasta.core import geo
from raasta.core.contracts import CRS_WGS84, validate_frame
from raasta.verify.survey import Survey

LON0, LAT0 = 77.0, 28.45
CRS = geo.metric_crs(LON0, LAT0)
_X0, _Y0 = (float(v) for v in geo.lonlat_to_xy(CRS, LON0, LAT0))
SEG_M = 100.0


def true_lonlat(t: float, lateral: float = 0.0) -> tuple[float, float]:
    """Lon/lat of true chainage ``t``, ``lateral`` metres right of eastward travel (south)."""
    lon, lat = geo.xy_to_lonlat(CRS, _X0 + t, _Y0 - lateral)
    return float(lon), float(lat)


class Road:
    def __init__(
        self,
        name: str = "s",
        start: float = 0.0,
        end: float = 1000.0,
        *,
        reverse: bool = False,
        lateral: float = 0.0,
        captured: str = "2026-01-10",
        blind: frozenset[str] = frozenset(),
        image_step: float = 5.0,
        camera: str | None = "Test camera, 1920x1080",
    ) -> None:
        self.name, self.start, self.end, self.reverse, self.lateral = (
            name,
            start,
            end,
            reverse,
            lateral,
        )
        self.captured = pd.Timestamp(captured, tz="UTC")
        self.blind = blind
        self.camera = camera
        self.length = end - start
        self.image_ch = list(
            np.arange(0.0, self.length + 1e-9, image_step)
        )  # survey chainage, forward images
        self.backward_ch: list[float] = []
        self.obs: list[dict[str, Any]] = []
        self.distress: dict[float, dict[str, Any]] = {}
        self.drains: dict[tuple[float, str], str] = {}

    # -- survey frame ------------------------------------------------------------------------
    def ch(self, t: float) -> float:
        return self.end - t if self.reverse else t - self.start

    def side(self, side: str) -> str:
        return {"L": "R", "R": "L"}.get(side, side) if self.reverse else side

    # -- building -------------------------------------------------------------------------------
    def gap(self, t0: float, t1: float) -> Road:
        """No forward images taken between true chainages t0 and t1."""
        a, b = sorted((self.ch(t0), self.ch(t1)))
        self.image_ch = [c for c in self.image_ch if not (a <= c <= b)]
        return self

    def backward_images(self, t0: float, t1: float, step: float = 5.0) -> Road:
        a, b = sorted((self.ch(t0), self.ch(t1)))
        self.backward_ch += list(np.arange(a, b + 1e-9, step))
        return self

    def add(self, cls: str, t: float, side: str = "L", **kw: Any) -> Road:
        """An observation at true chainage ``t`` (side relative to eastward travel)."""
        kind = (
            "asset"
            if cls in ("traffic_sign", "crash_barrier", "delineator", "marking_faded")
            else "distress"
        )
        self.obs.append({"class_name": cls, "kind": kind, "t": t, "side": side, **kw})
        return self

    def set_distress(self, seg_start: float, **kw: Any) -> Road:
        """Distress values of the segment starting at survey chainage ``seg_start`` (cracking, cracking_lo, ...)."""
        self.distress.setdefault(seg_start, {}).update(kw)
        return self

    def drain(self, seg_start: float, side: str, state: str) -> Road:
        self.drains[(seg_start, side)] = state
        return self

    # -- tables ---------------------------------------------------------------------------------
    def _centreline(self) -> gpd.GeoDataFrame:
        ts = np.linspace(self.start, self.end, 21)
        if self.reverse:
            ts = ts[::-1]
        coords = [true_lonlat(float(t), self.lateral) for t in ts]
        df = pd.DataFrame(
            {
                "corridor_id": [self.name],
                "length_m": [self.length],
                "osm_way_ids": [[1]],
                "carriageway_width_m": [7.0],
                "lanes": [2],
                "maxspeed_kmh": [None],
                "highway_class": ["trunk"],
                "width_profile": [None],
            }
        )
        return validate_frame(
            "centreline", gpd.GeoDataFrame(df, geometry=[LineString(coords)], crs=CRS_WGS84)
        )  # type: ignore[return-value]

    def _qc(self) -> pd.DataFrame:
        rows = [(c, 0.0) for c in self.image_ch] + [(c, 180.0) for c in self.backward_ch]
        df = pd.DataFrame(
            {
                "image_id": [f"{self.name}_img{i:05d}" for i in range(len(rows))],
                "keep": True,
                "reason": None,
                "blur_var": 120.0,
                "chainage_m": [float(c) for c, _ in rows],
                "offset_m": 1.5,
                "heading_delta_deg": [float(h) for _, h in rows],
                "bin_id": list(range(len(rows))),
                "is_night": False,
            }
        )
        return validate_frame("images_qc", df)

    def _observations(self) -> gpd.GeoDataFrame:
        rows = []
        geoms = []
        for i, o in enumerate(sorted(self.obs, key=lambda o: o["t"])):
            lateral = -5.0 if o["side"] == "L" else (5.0 if o["side"] == "R" else 0.0)
            rows.append(
                {
                    "obs_id": f"{self.name}_obs{i:04d}",
                    "kind": o["kind"],
                    "class_name": o["class_name"],
                    "chainage_m": self.ch(float(o["t"])),
                    "offset_m": abs(lateral),
                    "side": self.side(o["side"]),
                    "extent_m2": o.get("extent_m2"),
                    "extent_lo_m2": o.get("extent_lo_m2", o.get("extent_m2")),
                    "extent_hi_m2": o.get("extent_hi_m2", o.get("extent_m2")),
                    "along_m": o.get("along_m"),
                    "across_m": None,
                    "n_views": 2,
                    "best_det_id": f"{self.name}_det{i:04d}",
                    "best_image_id": f"{self.name}_best{i:04d}",
                    "mean_score": float(o.get("score", 0.8)),
                    "sign_type": o.get("sign_type"),
                    "condition": o.get("condition"),
                    "condition_score": None,
                }
            )
            geoms.append(Point(true_lonlat(float(o["t"]), lateral)))
        cols = [
            "obs_id", "kind", "class_name", "chainage_m", "offset_m", "side", "extent_m2", "extent_lo_m2",
            "extent_hi_m2", "along_m", "across_m", "n_views", "best_det_id", "best_image_id", "mean_score",
            "sign_type", "condition", "condition_score",
        ]  # fmt: skip
        df = pd.DataFrame(rows, columns=cols)
        return validate_frame("observations", gpd.GeoDataFrame(df, geometry=geoms, crs=CRS_WGS84))  # type: ignore[return-value]

    def _segments(self) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
        starts = np.arange(0.0, self.length - 1e-9, SEG_M)
        seg_rows, dist_rows, drain_rows, geoms = [], [], [], []
        for s0 in starts:
            s1 = min(s0 + SEG_M, self.length)
            sid = f"{self.name}_seg{int(s0):05d}"
            d = self.distress.get(float(s0), {})
            assessable = bool(d.get("assessable", True))
            crack = d.get("cracking", 0.0) if assessable else None
            pot = d.get("potholes", 0.0) if assessable else None
            seg_rows.append(
                {
                    "segment_id": sid,
                    "ch_start_m": float(s0),
                    "ch_end_m": float(s1),
                    "area_m2": 700.0,
                    "imaged_area_m2": 700.0 if assessable else 100.0,
                    "coverage_frac": 1.0 if assessable else 0.1,
                    "assessable": assessable,
                }
            )
            t0 = self.end - s0 if self.reverse else self.start + s0
            t1 = self.end - s1 if self.reverse else self.start + s1
            geoms.append(LineString([true_lonlat(t0, self.lateral), true_lonlat(t1, self.lateral)]))
            dist_rows.append(
                {
                    "segment_id": sid,
                    "cracking_pct": crack,
                    "cracking_lo": d.get("cracking_lo", crack),
                    "cracking_hi": d.get("cracking_hi", crack),
                    "ravelling_pct": None,
                    "ravelling_lo": None,
                    "ravelling_hi": None,
                    "potholes_pct": pot,
                    "potholes_lo": pot,
                    "potholes_hi": pot,
                    "patching_pct": None,
                    "patching_lo": None,
                    "patching_hi": None,
                    "edge_break_m": None,
                    "rating_params": "{}",
                    "rating_irc_norm": 3.0 if assessable else None,
                    "rating_irc_published": 3.0 if assessable else None,
                    "rating_lo": 3.0 if assessable else None,
                    "rating_hi": 3.0 if assessable else None,
                    "band": "Good" if assessable else None,
                    "n_params_assessed": 2 if assessable else 0,
                }
            )
            for side in ("L", "R"):
                state = self.drains.get((float(s0), side), "drain_clear")
                if state == "absent":
                    continue
                drain_rows.append(
                    {
                        "segment_id": sid,
                        "side": side,
                        "state": state,
                        "confidence": 1.0,
                        "n_images": 10,
                        "df_hdm4": 3.0,
                    }
                )
        segs = validate_frame(
            "segments", gpd.GeoDataFrame(pd.DataFrame(seg_rows), geometry=geoms, crs=CRS_WGS84)
        )
        return (
            segs,  # type: ignore[return-value]
            validate_frame("segment_distress", pd.DataFrame(dist_rows)),
            validate_frame("segment_drainage", pd.DataFrame(drain_rows)),
        )

    def build(self) -> Survey:
        segs, dist, drains = self._segments()
        return Survey(
            name=self.name,
            centreline=self._centreline(),
            observations=pd.DataFrame(self._observations()),
            segments=pd.DataFrame(segs),
            segment_distress=dist,
            segment_drainage=drains,
            images_qc=self._qc(),
            captured_from=self.captured,
            captured_to=self.captured + pd.Timedelta(hours=1),
            blind=self.blind,
            corridor_id=self.name,
            camera=self.camera,
        )


def work(
    code: str,
    t0: float,
    t1: float | None = None,
    qty: float = 1.0,
    *,
    side: str | None = None,
    sign_type: str | None = None,
    direction: str = "forward",
    work_id: str = "w1",
    amount: float | None = 1000.0,
    lateral: float = 0.0,
) -> dict[str, Any]:
    """One work row (``WORK_COLUMNS``) at true chainage ``t0``..``t1``."""
    t1 = t0 if t1 is None else t1
    lon0, lat0 = true_lonlat(t0, lateral)
    lon1, lat1 = true_lonlat(t1, lateral)
    return {
        "work_id": work_id,
        "source": "test",
        "treatment_code": code,
        "description": code,
        "unit": "each",
        "claimed_qty": float(qty),
        "amount_inr": amount,
        "side": side,
        "direction": direction,
        "sign_type": sign_type,
        "ref_ch_from_m": t0,
        "ref_ch_to_m": t1,
        "lon_from": lon0,
        "lat_from": lat0,
        "lon_to": lon1,
        "lat_to": lat1,
        "origin": "test",
    }


def works(*rows: dict[str, Any]) -> pd.DataFrame:
    out = []
    for i, r in enumerate(rows):
        r = dict(r)
        if r["work_id"] == "w1" and len(rows) > 1:
            r["work_id"] = f"w{i + 1}"
        out.append(r)
    return pd.DataFrame(out)
