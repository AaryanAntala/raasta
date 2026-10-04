"""Synthetic corridor fixture (task A6; PLAN §12 M1, §13; IMPLEMENTATION A6).

A deterministic, made-up 2.2 km road with known geometry and known objects. A pinhole camera is
"driven" along it and the ground-truth objects are rendered into per-image pixel boxes, so every
analytics stage can be developed and tested without real imagery or a GPU.

The output uses the real artefact contracts (``images``, ``images_qc``, ``detections``,
``crop_labels``, ``centreline``), plus ``osm_features.json`` (what S11 will later read from OSM),
``truth.json`` (ground truth and expected answers) and ``README.md``.

Conventions
-----------
* Chainage is measured along the polyline (vertices every 5 m on the analytic path).
* Offsets are **signed**, positive to the right of the direction of travel. India drives on the
  left, so the survey vehicle is at offset -1.75 m.
* Camera: 1920x1080, f = 1000 px, principal point (960, 540), height 1.4 m, zero pitch, heading
  along the road tangent at the camera position.
* Ground objects (distress, faded markings) are rectangles on the road surface aligned with the
  road; assets (signs, barriers, delineators) are upright billboards perpendicular to the viewing
  direction with their base on the ground.

Box footprint inversion (used by task D2; see ADR-003)
------------------------------------------------------
For a ground rectangle aligned with the camera axes, spanning depths ``Zn..Zf`` and lateral
positions ``X1..X2``, the pixel box is ``v_bottom = cy + f*h/Zn``, ``v_top = cy + f*h/Zf`` and
``u1/u2`` determined by the *near* edge if the rectangle straddles the optical axis, otherwise by
the far edge on the inner side. Inverting exactly: ``Zn = f*h/(v_bottom - cy)``,
``Zf = f*h/(v_top - cy)``; if ``u1 >= cx``: ``X1 = (u1-cx)*Zf/f``, ``X2 = (u2-cx)*Zn/f``;
elif ``u2 <= cx``: ``X1 = (u1-cx)*Zn/f``, ``X2 = (u2-cx)*Zf/f``; else both use ``Zn``.
Area = ``(X2-X1)*(Zf-Zn)``. For billboards: ``Z = f*h/(v_bottom-cy)``, ``X = (u_mid-cx)*Z/f``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from raasta.core import geo
from raasta.core.artefacts import write_artefact
from raasta.core.config import Config, load_config
from raasta.core.contracts import CRS_WGS84

FIXTURE_ID = "synthetic"
ORIGIN_LONLAT = (77.0, 28.0)  # made-up location (northern India, UTM 43N)
START_BEARING_DEG = 90.0  # heading east
STEP_M = 5.0
CARRIAGEWAY_WIDTH_M = 7.0
LANES = 2
MAXSPEED_KMH = 100.0
GAP_M = (1100.0, 1200.0)  # no images strictly inside this chainage range
CAPTURE_START = datetime(2025, 6, 15, 10, 0, 0, tzinfo=UTC)
CAPTURE_STEP_S = 0.3
MODEL_VERSION = "fixture-1"


@dataclass(frozen=True)
class Camera:
    f: float = 1000.0
    cx: float = 960.0
    cy: float = 540.0
    width: int = 1920
    height: int = 1080
    height_m: float = 1.4
    lateral_offset_m: float = -1.75  # left lane (signed, positive = right)
    z_min_ground: float = 3.0  # ground objects fully beyond this depth
    z_max_ground: float = 30.0  # and with the far edge within this depth
    z_min_upright: float = 5.0
    z_max_upright: float = 60.0


CAM = Camera()


# --------------------------------------------------------------------------------------------
# road layout
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Piece:
    kind: Literal["straight", "right", "left"]
    length_m: float
    radius_m: float | None = None


LAYOUT: tuple[Piece, ...] = (
    Piece("straight", 400),
    Piece("right", 120, 150),  # curve_1  400-520
    Piece("straight", 110),  # tangent 110 m (< 120: reverse bend)
    Piece("left", 110, 180),  # curve_2  630-740
    Piece("straight", 260),
    Piece("right", 150, 400),  # curve_3 1000-1150 (no warrant: V_safe above 100 km/h)
    Piece("straight", 700),
    Piece("right", 60, 300),  # curve_4 1850-1910
    Piece("straight", 130),  # tangent 130 m (>= 120: no reverse bend)
    Piece("left", 60, 300),  # curve_5 2040-2100
    Piece("straight", 100),
)
TOTAL_LENGTH_M = sum(p.length_m for p in LAYOUT)  # 2200


def build_path_xy(
    x0: float,
    y0: float,
    layout: tuple[Piece, ...] | None = None,
    start_bearing_deg: float = START_BEARING_DEG,
) -> np.ndarray:
    """Vertices (n, 2) in metres every ``STEP_M`` of arc length along the analytic path."""
    pts = [(x0, y0)]
    x, y = x0, y0
    phi = math.radians(90.0 - start_bearing_deg)  # math angle, counter-clockwise from east
    for piece in layout or LAYOUT:
        n = round(piece.length_m / STEP_M)
        for k in range(1, n + 1):
            s = k * STEP_M
            if piece.kind == "straight":
                px = x + s * math.cos(phi)
                py = y + s * math.sin(phi)
            elif piece.kind == "right":
                assert piece.radius_m
                ph = phi - s / piece.radius_m
                px = x + piece.radius_m * (math.sin(phi) - math.sin(ph))
                py = y + piece.radius_m * (math.cos(ph) - math.cos(phi))
            else:
                assert piece.radius_m
                ph = phi + s / piece.radius_m
                px = x + piece.radius_m * (math.sin(ph) - math.sin(phi))
                py = y + piece.radius_m * (math.cos(phi) - math.cos(ph))
            pts.append((px, py))
        # advance the piece origin and heading
        last = pts[-1]
        if piece.kind == "right":
            assert piece.radius_m
            phi -= piece.length_m / piece.radius_m
        elif piece.kind == "left":
            assert piece.radius_m
            phi += piece.length_m / piece.radius_m
        x, y = last
    return np.asarray(pts, dtype=np.float64)


def curve_table() -> list[dict[str, Any]]:
    """Nominal curves from the layout (chainages in metres, radius in metres)."""
    out: list[dict[str, Any]] = []
    s = 0.0
    for piece in LAYOUT:
        if piece.kind != "straight":
            out.append(
                {
                    "id": f"curve_{len(out) + 1}",
                    "direction": piece.kind,
                    "radius_m": piece.radius_m,
                    "ch_start_m": s,
                    "ch_end_m": s + piece.length_m,
                }
            )
        s += piece.length_m
    return out


# --------------------------------------------------------------------------------------------
# ground-truth objects
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GroundObject:
    oid: str
    model: Literal["A", "B"]
    class_name: str
    ch: float
    offset: float  # signed, positive = right
    along: float
    across: float
    ellipse: bool = False  # extent = area * pi/4 (potholes)

    @property
    def extent_m2(self) -> float:
        area = self.along * self.across
        return area * math.pi / 4.0 if self.ellipse else area


@dataclass(frozen=True)
class Upright:
    oid: str
    model: Literal["A", "B"]
    class_name: str
    ch: float
    offset: float
    width: float
    height: float
    sign_type: str | None = None
    condition: str | None = None


def ground_objects() -> list[GroundObject]:
    objs: list[GroundObject] = []
    # five potholes in segment 200-300, all more than 2 m apart
    for i, (ch, off) in enumerate([(230, -1.5), (233, 1.0), (236, -0.5), (260, 1.5), (264, -1.5)]):
        objs.append(GroundObject(f"pothole_{i + 1}", "A", "pothole", ch, off, 0.6, 0.5, True))
    # ten 2 m x 2 m alligator patches in segment 800-900
    for i in range(10):
        ch = 805 + 10 * i
        off = -1.0 if i % 2 == 0 else 1.0
        objs.append(GroundObject(f"alligator_{i + 1}", "A", "alligator_crack", ch, off, 2.0, 2.0))
    # four ravelling patches in segment 1400-1500
    for i, ch in enumerate([1405, 1420, 1435, 1450]):
        objs.append(GroundObject(f"ravelling_{i + 1}", "A", "ravelling", ch, 0.5, 2.0, 2.0))
    objs += [
        GroundObject("transverse_1", "A", "transverse_crack", 120, -0.5, 0.3, 3.0),
        GroundObject("transverse_2", "A", "transverse_crack", 600, 0.0, 0.3, 3.0),
        GroundObject("longitudinal_1", "A", "longitudinal_crack", 340, 1.2, 3.0, 0.2),
        GroundObject("longitudinal_2", "A", "longitudinal_crack", 1600, -1.2, 3.0, 0.2),
        GroundObject("patch_1", "A", "patch", 560, 1.0, 2.0, 1.5),
        GroundObject("patch_2", "A", "patch", 1650, -1.0, 2.0, 1.5),
        GroundObject("edge_break_1", "A", "edge_break", 960, 3.2, 4.0, 0.5),
        GroundObject("edge_break_2", "A", "edge_break", 1800, -3.2, 4.0, 0.5),
    ]
    for i, ch in enumerate([30, 90, 150]):
        objs.append(
            GroundObject(f"marking_faded_{i + 1}", "B", "marking_faded", ch, 0.0, 2.0, 0.15)
        )
    return objs


def upright_objects() -> list[Upright]:
    objs: list[Upright] = [
        Upright("sign_speed_60", "B", "traffic_sign", 60, -4.5, 0.9, 2.5, "speed_limit", "ok"),
        Upright(
            "sign_curve_right_190", "B", "traffic_sign", 190, -4.5, 0.9, 2.5, "curve_right", "ok"
        ),
        Upright(
            "sign_school_1290", "B", "traffic_sign", 1290, -4.5, 0.9, 2.5, "school_ahead", "faded"
        ),
        Upright("sign_speed_1600", "B", "traffic_sign", 1600, -4.5, 0.9, 2.5, "speed_limit", "ok"),
    ]
    # bridge approach 1675-1700: left barrier damaged, right barrier ok
    for ch in (1676, 1686, 1696):  # 10 m apart: farther than the asset clustering radius
        objs.append(
            Upright(f"barrier_L_{ch}", "B", "crash_barrier", ch, -4.2, 2.0, 0.75, None, "damaged")
        )
        objs.append(
            Upright(f"barrier_R_{ch}", "B", "crash_barrier", ch, 4.2, 2.0, 0.75, None, "ok")
        )
    # delineators on the outside (left side) of the right-hand curve 3
    for ch in range(1000, 1151, 25):
        objs.append(Upright(f"delineator_{ch}", "B", "delineator", ch, -4.0, 0.15, 0.8))
    return objs


# drainage ground truth per 100 m segment and side (default drain_clear)
DRAIN_OVERRIDES: dict[str, dict[int, str]] = {
    "L": {5: "drain_blocked", 14: "no_drain_visible"},
    "R": {8: "drain_blocked", 16: "drain_blocked"},
}


def drain_state(side: str, seg_index: int) -> str:
    return DRAIN_OVERRIDES[side].get(seg_index, "drain_clear")


# --------------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------------
@dataclass
class Pose:
    index: int
    chainage: float
    x: float
    y: float
    heading_deg: float
    fwd: tuple[float, float]
    right: tuple[float, float]


def make_poses(line: LineString) -> list[Pose]:
    poses: list[Pose] = []
    k = 0
    for i in range(round(TOTAL_LENGTH_M / STEP_M) + 1):
        s = min(i * STEP_M, line.length)
        if GAP_M[0] < s < GAP_M[1]:
            continue
        p = geo.point_at(line, s, CAM.lateral_offset_m)
        h = geo.bearing_deg(line, s)
        hr = math.radians(h)
        poses.append(
            Pose(k, s, p.x, p.y, h, (math.sin(hr), math.cos(hr)), (math.cos(hr), -math.sin(hr)))
        )
        k += 1
    return poses


def _to_camera(pose: Pose, x: float, y: float) -> tuple[float, float]:
    """World point to camera frame: ``(X right, Z forward)``."""
    dx, dy = x - pose.x, y - pose.y
    return dx * pose.right[0] + dy * pose.right[1], dx * pose.fwd[0] + dy * pose.fwd[1]


def render_ground(
    line: LineString, pose: Pose, o: GroundObject
) -> tuple[float, float, float, float, float] | None:
    c = geo.point_at(line, o.ch, o.offset)
    tx, ty = geo.tangent(line, o.ch)
    nx, ny = ty, -tx  # right-hand normal
    us: list[float] = []
    vs: list[float] = []
    zs: list[float] = []
    for sa in (-0.5, 0.5):
        for sb in (-0.5, 0.5):
            wx = c.x + sa * o.along * tx + sb * o.across * nx
            wy = c.y + sa * o.along * ty + sb * o.across * ny
            x, z = _to_camera(pose, wx, wy)
            if z < CAM.z_min_ground:
                return None
            us.append(CAM.cx + CAM.f * x / z)
            vs.append(CAM.cy + CAM.f * CAM.height_m / z)
            zs.append(z)
    if max(zs) > CAM.z_max_ground:
        return None
    u1, u2, v1, v2 = min(us), max(us), min(vs), max(vs)
    if u1 < 0 or u2 > CAM.width or v1 < 0 or v2 > CAM.height:
        return None
    return u1, v1, u2, v2, min(zs)


def render_upright(
    line: LineString, pose: Pose, o: Upright
) -> tuple[float, float, float, float, float] | None:
    c = geo.point_at(line, o.ch, o.offset)
    x, z = _to_camera(pose, c.x, c.y)
    if not (CAM.z_min_upright <= z <= CAM.z_max_upright):
        return None
    u1 = CAM.cx + CAM.f * (x - o.width / 2) / z
    u2 = CAM.cx + CAM.f * (x + o.width / 2) / z
    v2 = CAM.cy + CAM.f * CAM.height_m / z
    v1 = CAM.cy + CAM.f * (CAM.height_m - o.height) / z
    if u1 < 0 or u2 > CAM.width or v1 < 0 or v2 > CAM.height:
        return None
    return u1, v1, u2, v2, z


def _score(z: float) -> float:
    return float(min(0.95, max(0.5, 0.95 - 0.012 * z)))


# --------------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------------
@dataclass
class Fixture:
    images: pd.DataFrame
    images_qc: pd.DataFrame
    detections: pd.DataFrame
    crop_labels: pd.DataFrame
    centreline: gpd.GeoDataFrame
    osm_features: dict[str, Any]
    truth: dict[str, Any] = field(default_factory=dict)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _irc_param_rating(x: float, poor_above: float, good_below: float) -> float:
    """IRC:82 per-parameter rating, truncated to one decimal (see PLAN §8.5; Appendix-4 example)."""
    if x > poor_above:
        r = 1.0
    elif x >= good_below:
        r = 1.0 + (poor_above - x) / (poor_above - good_below)
    else:
        r = 2.0 + (good_below - x) / good_below
    return math.floor(r * 10 + 1e-9) / 10


def build(cfg: Config | None = None) -> Fixture:
    cfg = cfg or load_config()
    crs = geo.metric_crs(*ORIGIN_LONLAT)
    x0, y0 = geo.lonlat_to_xy(crs, ORIGIN_LONLAT[0], ORIGIN_LONLAT[1])
    xy = build_path_xy(float(x0), float(y0))
    line = LineString(xy)
    n_a = cfg.taxonomy.model_a.ids()
    n_b = cfg.taxonomy.model_b.ids()

    poses = make_poses(line)
    ground = ground_objects()
    uprights = upright_objects()

    # -- images ----------------------------------------------------------------------------
    img_rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []
    for p in poses:
        lon, lat = geo.xy_to_lonlat(crs, p.x, p.y)
        iid = f"fx_{p.index:05d}"
        img_rows.append(
            {
                "image_id": iid,
                "source": "fixture",
                "sequence_id": "SEQ-FWD-1",
                "captured_at": pd.Timestamp(
                    CAPTURE_START + timedelta(seconds=CAPTURE_STEP_S * p.index)
                ),
                "lon": float(lon),
                "lat": float(lat),
                "heading_deg": p.heading_deg,
                "position_is_computed": True,
                "camera_type": "perspective",
                "fx": CAM.f,
                "fy": CAM.f,
                "cx": CAM.cx,
                "cy": CAM.cy,
                "k1": 0.0,
                "k2": 0.0,
                "width": CAM.width,
                "height": CAM.height,
                "make": "FixtureCam",
                "model": "Synthetic1",
                "quality_score": 0.9,
                "local_path": f"fixture://images/{iid}.jpg",
                "sha256": _sha(iid),
            }
        )
        ch, off, _ = geo.locate(line, Point(p.x, p.y))
        qc_rows.append(
            {
                "image_id": iid,
                "keep": True,
                "reason": None,
                "blur_var": 120.0,
                "chainage_m": ch,
                "offset_m": off,
                "heading_delta_deg": abs(
                    geo.angle_diff_deg(p.heading_deg, geo.bearing_deg(line, ch))
                ),
                "bin_id": int(p.chainage // STEP_M),
                "is_night": False,
            }
        )
    images = pd.DataFrame(img_rows)
    images_qc = pd.DataFrame(qc_rows)

    # -- detections and crop labels --------------------------------------------------------
    det_rows: list[dict[str, Any]] = []
    crop_rows: list[dict[str, Any]] = []
    views: Counter[str] = Counter()
    n_det = 0

    def add_det(
        iid: str, o_model: str, cls: str, box: tuple[float, float, float, float, float]
    ) -> str:
        nonlocal n_det
        n_det += 1
        det_id = f"det_{n_det:06d}"
        u1, v1, u2, v2, z = box
        ids = n_a if o_model == "A" else n_b
        det_rows.append(
            {
                "det_id": det_id,
                "image_id": iid,
                "model": o_model,
                "class_id": ids[cls],
                "class_name": cls,
                "score": _score(z),
                "x1": u1,
                "y1": v1,
                "x2": u2,
                "y2": v2,
                "model_version": MODEL_VERSION,
            }
        )
        return det_id

    for p in poses:
        iid = f"fx_{p.index:05d}"
        for g in ground:
            box = render_ground(line, p, g)
            if box is not None:
                add_det(iid, g.model, g.class_name, box)
                views[g.oid] += 1
        for u in uprights:
            box = render_upright(line, p, u)
            if box is not None:
                det_id = add_det(iid, u.model, u.class_name, box)
                views[u.oid] += 1
                if u.sign_type:
                    crop_rows.append(_crop(det_id, iid, None, "C", u.sign_type, 0.9))
                if u.condition:
                    crop_rows.append(_crop(det_id, iid, None, "D", u.condition, 0.85))
        seg = int(p.chainage // 100)
        for side in ("L", "R"):
            crop_rows.append(_crop(None, iid, side, "E", drain_state(side, seg), 0.9))
    detections = pd.DataFrame(det_rows)
    crop_labels = pd.DataFrame(crop_rows)

    # -- centreline artefact and OSM stub --------------------------------------------------
    lon_v, lat_v = geo.xy_to_lonlat(crs, xy[:, 0], xy[:, 1])
    centreline = gpd.GeoDataFrame(
        [
            {
                "corridor_id": FIXTURE_ID,
                "length_m": float(line.length),
                "osm_way_ids": [1001],
                "carriageway_width_m": CARRIAGEWAY_WIDTH_M,
                "lanes": LANES,
                "maxspeed_kmh": MAXSPEED_KMH,
                "highway_class": "primary",
                "width_profile": None,
            }
        ],
        geometry=[LineString(np.column_stack([lon_v, lat_v]))],
        crs=CRS_WGS84,
    )

    def lonlat(ch: float, off: float) -> list[float]:
        p = geo.point_at(line, ch, off)
        lo, la = geo.xy_to_lonlat(crs, p.x, p.y)
        return [float(lo), float(la)]

    osm_features = {
        "way": {
            "id": 1001,
            "ref": "SYN-1",
            "highway": "primary",
            "maxspeed": int(MAXSPEED_KMH),
            "lanes": LANES,
            "width": CARRIAGEWAY_WIDTH_M,
            "surface": "asphalt",
        },
        "features": [
            {
                "type": "junction",
                "junction_type": "t_junction",
                "side": "L",
                "ch_m": 1300.0,
                "lonlat": lonlat(1300, 0),
            },
            {
                "type": "school",
                "side": "L",
                "ch_m": 1500.0,
                "offset_m": -50.0,
                "lonlat": lonlat(1500, -50),
            },
            {"type": "bridge", "ch_start_m": 1700.0, "ch_end_m": 1750.0, "lonlat": lonlat(1725, 0)},
        ],
    }

    truth = build_truth(cfg, line, poses, ground, uprights, views, images, images_qc)
    return Fixture(images, images_qc, detections, crop_labels, centreline, osm_features, truth)


def _crop(
    det_id: str | None, iid: str, side: str | None, clf: str, label: str, score: float
) -> dict[str, Any]:
    return {
        "det_id": det_id,
        "image_id": iid,
        "side": side,
        "classifier": clf,
        "label": label,
        "score": score,
    }


# --------------------------------------------------------------------------------------------
# truth
# --------------------------------------------------------------------------------------------
def build_truth(
    cfg: Config,
    line: LineString,
    poses: list[Pose],
    ground: list[GroundObject],
    uprights: list[Upright],
    views: Counter[str],
    images: pd.DataFrame,
    images_qc: pd.DataFrame,
) -> dict[str, Any]:
    g = cfg.pipeline.geometry
    e_plus_f = g.superelevation_e.value + g.side_friction_f.value
    warrant_kmh = cfg.rules.tables.warrants.curve_speed_diff_kmh.value
    plain_tangent = cfg.rules.tables.warrants.reverse_bend_max_tangent_m_plain.value
    siting = {"min_m": 180.0, "max_m": 245.0}  # Table 15.1, speeds above 80 km/h

    curves = curve_table()
    for c in curves:
        v_safe = math.sqrt(127.0 * c["radius_m"] * e_plus_f)
        c["v_safe_kmh"] = round(v_safe, 3)
        c["v_app_kmh"] = MAXSPEED_KMH
        c["warrants_curve_sign"] = bool(MAXSPEED_KMH - v_safe > warrant_kmh)
    reverse_bends = []
    for a, b in pairwise(curves):
        tangent = b["ch_start_m"] - a["ch_end_m"]
        if a["direction"] != b["direction"]:
            reverse_bends.append(
                {
                    "curves": [a["id"], b["id"]],
                    "tangent_m": tangent,
                    "warrants_reverse_bend_sign": bool(tangent < plain_tangent),
                }
            )

    objects: list[dict[str, Any]] = []
    for o in ground:
        objects.append(
            {
                "id": o.oid,
                "model": o.model,
                "class_name": o.class_name,
                "kind": "ground",
                "chainage_m": o.ch,
                "offset_m": o.offset,
                "side": "R" if o.offset > 0 else ("L" if o.offset < 0 else "C"),
                "along_m": o.along,
                "across_m": o.across,
                "extent_m2": o.extent_m2,
                "n_views": views[o.oid],
            }
        )
    for u in uprights:
        objects.append(
            {
                "id": u.oid,
                "model": u.model,
                "class_name": u.class_name,
                "kind": "upright",
                "chainage_m": u.ch,
                "offset_m": u.offset,
                "side": "R" if u.offset > 0 else "L",
                "width_m": u.width,
                "height_m": u.height,
                "sign_type": u.sign_type,
                "condition": u.condition,
                "n_views": views[u.oid],
            }
        )

    # expected segment quantities and ratings (independent small calculation, PLAN §8.5)
    area = 100.0 * CARRIAGEWAY_WIDTH_M
    table = cfg.irc82.highway
    obs_params = {"cracking", "ravelling", "potholes", "patching"}
    param_of = cfg.taxonomy.irc82_parameter

    def segment(ch0: float) -> dict[str, Any]:
        qty = dict.fromkeys(obs_params, 0.0)
        for o in ground:
            p = param_of.get(o.class_name) if o.model == "A" else None
            if p in obs_params and ch0 <= o.ch < ch0 + 100:
                qty[p] += o.extent_m2 / area * 100.0
        ratings = {
            p: _irc_param_rating(qty[p], table[p].poor_above.value, table[p].good_below.value)
            for p in obs_params
        }
        wsum = sum(table[p].weight.value for p in obs_params)
        norm = sum(table[p].weight.value * ratings[p] for p in obs_params) / wsum
        norm = math.floor(norm * 10 + 1e-9) / 10
        band = "Poor" if norm <= 1.0 else ("Fair" if norm <= 2.0 else "Good")
        return {
            "ch_start_m": ch0,
            "ch_end_m": ch0 + 100.0,
            "area_m2": area,
            "quantities_pct": {k: round(v, 6) for k, v in qty.items()},
            "param_ratings": ratings,
            "rating_irc_norm": norm,
            "band": band,
        }

    imgs_per_segment = Counter(int(c // 100) for c in images_qc["chainage_m"])
    drainage = []
    for seg in range(int(TOTAL_LENGTH_M // 100)):
        for side in ("L", "R"):
            n = imgs_per_segment.get(seg, 0)
            drainage.append(
                {
                    "segment_index": seg,
                    "ch_start_m": seg * 100.0,
                    "side": side,
                    "n_images": n,
                    "expected_state": drain_state(side, seg) if n >= 3 else "not_visible",
                }
            )

    expected_findings = [
        {
            "rule_id": "CURVE_WARNING_SIGN",
            "target": "curve_2",
            "finding_type": "missing",
            "sign_type": "curve_left",
            "window_m": [630 - siting["max_m"], 630 - siting["min_m"]],
            "note": "no curve-left sign anywhere near curve 2",
        },
        {
            "rule_id": "CURVE_WARNING_SIGN",
            "target": "curve_1",
            "finding_type": "present_ok",
            "matched_object": "sign_curve_right_190",
            "window_m": [400 - siting["max_m"], 400 - siting["min_m"]],
        },
        {
            "rule_id": "REVERSE_BEND_SIGN",
            "target": "curve_1+curve_2",
            "finding_type": "missing",
            "sign_type": "reverse_bend",
            "note": "tangent 110 m < 120 m; the fixture has only a curve_right sign there",
        },
        {
            "rule_id": "SCHOOL_AHEAD",
            "target": "school_1500",
            "finding_type": "faded",
            "matched_object": "sign_school_1290",
            "window_m": [1500 - siting["max_m"], 1500 - siting["min_m"]],
        },
        {
            "rule_id": "BARRIER_BRIDGE_APPROACH",
            "target": "bridge_1700",
            "side": "L",
            "finding_type": "damaged",
            "window_m": [1675, 1700],
        },
        {
            "rule_id": "BARRIER_BRIDGE_APPROACH",
            "target": "bridge_1700",
            "side": "R",
            "finding_type": "present_ok",
            "window_m": [1675, 1700],
        },
    ]
    no_requirement = [
        {"rule_id": "CURVE_WARNING_SIGN", "target": c["id"], "why": "V_safe not below V_app - 15"}
        for c in curves
        if not c["warrants_curve_sign"]
    ] + [
        {"rule_id": "REVERSE_BEND_SIGN", "target": "+".join(r["curves"]), "why": "tangent >= 120 m"}
        for r in reverse_bends
        if not r["warrants_reverse_bend_sign"]
    ]

    return {
        "fixture_id": FIXTURE_ID,
        "notes": (
            "Chainage is metres along the polyline; offsets are signed (+ right). The survey is "
            "forward-direction only, so requirements for the opposite approach are not_assessable. "
            "Only the findings in expected_findings and no_requirement are asserted; other rules "
            "(chevrons, delineators, junction sign, markings) produce unasserted findings."
        ),
        "camera": {**asdict(CAM)},
        "carriageway_width_m": CARRIAGEWAY_WIDTH_M,
        "total_length_m": float(line.length),
        "nominal_length_m": TOTAL_LENGTH_M,
        "gap_m": list(GAP_M),
        "n_images": len(images),
        "curves": curves,
        "reverse_bends": reverse_bends,
        "junctions": [{"ch_m": 1300.0, "type": "t_junction", "side": "L"}],
        "schools": [{"ch_m": 1500.0, "offset_m": -50.0}],
        "bridges": [{"ch_start_m": 1700.0, "ch_end_m": 1750.0}],
        "objects": objects,
        "expected_segments": [segment(0.0), segment(200.0), segment(800.0)],
        "expected_drainage": drainage,
        "expected_findings": expected_findings,
        "no_requirement": no_requirement,
        "extent_inversion": "see raasta.fixture module docstring and docs/decisions.md ADR-003",
    }


# --------------------------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------------------------
README = """# Synthetic corridor fixture

Generated by `raasta fixture build`. Do not edit by hand; changes need a code change in
`src/raasta/fixture.py` and regenerated files.

A made-up 2.2 km road (UTM zone 43N, about lon 77.0, lat 28.0) with five curves, a junction, a
school and a bridge, a forward-only survey (one image every 5 m, none between 1100 and 1200 m),
ground-truth objects rendered into pixel boxes, and the expected answers in `truth.json`.

| File | Contents |
|---|---|
| `images.parquet`, `images_qc.parquet`, `detections.parquet`, `crop_labels.parquet`, `centreline.geoparquet` | artefacts that satisfy `core/contracts.py` |
| `osm_features.json` | what stage S11 reads from OSM in real mode (junction, school, bridge, way tags) |
| `truth.json` | camera, curves, reverse bends, objects, expected segment ratings, drainage and findings |

See the module docstring of `raasta.fixture` for the camera model and the exact box inversion.
"""


def write_fixture(fx: Fixture, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_artefact("images", fx.images, out_dir)
    write_artefact("images_qc", fx.images_qc, out_dir)
    write_artefact("detections", fx.detections, out_dir)
    write_artefact("crop_labels", fx.crop_labels, out_dir)
    write_artefact("centreline", fx.centreline, out_dir)
    (out_dir / "osm_features.json").write_text(
        json.dumps(fx.osm_features, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "truth.json").write_text(
        json.dumps(fx.truth, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "README.md").write_text(README, encoding="utf-8")


def default_fixture_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "synthetic_corridor"


def build_fixture(out_dir: Path | None = None, cfg: Config | None = None) -> Path:
    """Build the fixture and write it to ``out_dir`` (default: the committed fixture folder)."""
    target = out_dir or default_fixture_dir()
    write_fixture(build(cfg), target)
    return target
