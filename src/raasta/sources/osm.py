"""OpenStreetMap corridor source (PLAN §4.5, §8.1; task B1).

``build_query`` asks Overpass for the ways of the corridor road (by ``ref``, or by explicit way ids),
the highways that touch them, and the schools, level crossings and water near them. The response is
cached on disk under the hash of the query, so a run is pinned to one OSM snapshot until the cache
is deleted. ``build_corridor`` then finds the route between the start and end points as a directed
shortest path over the corridor ways (so a dual carriageway yields the carriageway of the travel
direction) and returns the centreline plus the features that stage S11 reads (the same shape as the
fixture's ``osm_features.json``).

OSM data is ODbL: "© OpenStreetMap contributors" must be shown with any use of it.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
import re
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import httpx
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from raasta.core import geo
from raasta.core.config import Config, Corridor, OsmRef
from raasta.core.contracts import CRS_WGS84, columns

log = logging.getLogger(__name__)
ATTRIBUTION = "© OpenStreetMap contributors (ODbL)"
USER_AGENT = "raasta-poc/0.1 (Vorpix Technologies; road-asset research prototype)"  # Overpass rejects anonymous clients
BRIDGE_NO = {None, "no"}
LonLat = tuple[float, float]
MIN_ROUTE_RATIO = (
    0.5  # a route must be at least this share of the straight line between the asked points
)
SNAP_CANDIDATES = 40  # nearest nodes tried at each end when looking for a connected route


class OsmError(RuntimeError):
    """The corridor cannot be built from the OSM data (not found, not connected, too far)."""


# --------------------------------------------------------------------------------------------
# query and fetch
# --------------------------------------------------------------------------------------------
def ref_pattern(ref: str) -> str:
    """Regex matching ``ref`` in an OSM ``ref`` tag (values like ``NH 48;AH 47``, ``NH48``)."""
    m = re.fullmatch(r"\s*([A-Za-z]+)[\s-]*(\w+)\s*", ref)
    core = f"{m[1]} ?-?{m[2]}" if m else re.escape(ref.strip())
    return f"(^|;) *{core} *($|;)"


def ref_matches(ref: str, tag: str) -> bool:
    """Whether the OSM ``ref`` tag value ``tag`` names the road ``ref``; case and spacing do not matter ("nh352" finds "NH 352")."""
    return bool(re.search(ref_pattern(ref), tag, re.IGNORECASE))


def bbox_of(osm: OsmRef, margin_deg: float) -> tuple[float, float, float, float]:
    """``(south, west, north, east)`` around the start and end points."""
    if osm.start_lonlat is None or osm.end_lonlat is None:
        raise OsmError("the corridor needs osm.start_lonlat and osm.end_lonlat")
    (lo0, la0), (lo1, la1) = osm.start_lonlat, osm.end_lonlat
    return (
        min(la0, la1) - margin_deg,
        min(lo0, lo1) - margin_deg,
        max(la0, la1) + margin_deg,
        max(lo0, lo1) + margin_deg,
    )


def build_query(osm: OsmRef, cfg: Config) -> str:
    c = cfg.pipeline.osm
    s, w, n, e = bbox_of(osm, c.bbox_margin_deg)
    if osm.way_ids:
        main = f"way(id:{','.join(str(i) for i in osm.way_ids)})->.main;"
    elif osm.ref:
        main = f'way["highway"]["ref"~"{ref_pattern(osm.ref)}"]({s:.5f},{w:.5f},{n:.5f},{e:.5f})->.main;'
    else:
        raise OsmError("the corridor needs osm.ref or osm.way_ids")
    return f"""[out:json][timeout:{c.timeout_s}];
{main}
node(w.main)->.mainnodes;
way(bn.mainnodes)["highway"]->.touching;
(
  .main;
  .touching;
  nwr(around.main:{c.school_search_m:g})["amenity"="school"];
  nwr(around.main:{c.level_crossing_snap_m:g})["railway"="level_crossing"];
  nwr(around.main:{c.water_search_m:g})["natural"="water"];
  way(around.main:{c.water_search_m:g})["waterway"];
);
out geom;
"""


def query_key(query: str) -> str:
    return hashlib.sha256(query.encode()).hexdigest()[:16]


def fetch_overpass(
    query: str,
    cache_dir: Path,
    cfg: Config,
    *,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    retries: int = 3,
) -> dict[str, Any]:
    """The Overpass response for ``query``, from the cache when present."""
    path = cache_dir / f"overpass_{query_key(query)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    cache_dir.mkdir(parents=True, exist_ok=True)
    client = client or httpx.Client(timeout=cfg.pipeline.osm.timeout_s + 30)
    last = "no attempt made"
    for attempt in range(retries + 1):
        for url in cfg.pipeline.osm.endpoints:
            try:
                r = client.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT})
                if r.status_code == 200:
                    doc = r.json()
                    if "elements" in doc and "runtime error" not in str(doc.get("remark", "")):
                        tmp = path.with_suffix(".part")
                        tmp.write_text(json.dumps(doc), encoding="utf-8")
                        tmp.replace(path)
                        return doc  # type: ignore[no-any-return]
                    last = f"{url}: {doc.get('remark', 'no elements in response')}"
                else:
                    last = f"{url}: HTTP {r.status_code}"
            except (httpx.TransportError, ValueError) as exc:
                last = f"{url}: {type(exc).__name__}"
            log.warning("Overpass attempt failed (%s)", last)
        sleep(min(60.0, 5.0 * 2**attempt))
    raise OsmError(f"Overpass did not answer after {retries + 1} rounds: {last}")


# --------------------------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Way:
    id: int
    tags: dict[str, str]
    nodes: tuple[int, ...]
    coords: tuple[LonLat, ...]


def _parse_ways(doc: dict[str, Any]) -> dict[int, Way]:
    ways = {}
    for el in doc.get("elements", []):
        if el.get("type") == "way" and "highway" in el.get("tags", {}) and el.get("geometry"):
            coords = tuple((p["lon"], p["lat"]) for p in el["geometry"])
            ways[int(el["id"])] = Way(int(el["id"]), el["tags"], tuple(el["nodes"]), coords)
    return ways


def _element_geometry(el: dict[str, Any]) -> BaseGeometry | None:
    """A point, line or polygon for a node, way or relation of the response."""
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])
    if el["type"] == "way" and el.get("geometry"):
        pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
        closed = len(pts) >= 4 and pts[0] == pts[-1]
        return Polygon(pts) if closed else (LineString(pts) if len(pts) >= 2 else None)
    if el["type"] == "relation":
        rings = [
            [(p["lon"], p["lat"]) for p in m["geometry"]]
            for m in el.get("members", [])
            if m.get("role") == "outer" and m.get("geometry") and len(m["geometry"]) >= 4
        ]
        return Polygon(rings[0]) if rings else None
    return None


def _num(text: str | None) -> float | None:
    if not text:
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(mph|km/h)?", text)
    if not m:
        return None
    v = float(m[1])
    return v * 1.609344 if m[2] == "mph" else v


def _oneway(tags: dict[str, str]) -> int:
    v = tags.get("oneway")
    if v in ("yes", "true", "1"):
        return 1
    if v == "-1":
        return -1
    if v in ("no", "false", "0"):
        return 0
    return 1 if tags.get("junction") in ("roundabout", "circular") else 0


def _is_main(way: Way, osm: OsmRef) -> bool:
    if osm.way_ids:
        return way.id in osm.way_ids
    return bool(osm.ref and re.search(ref_pattern(osm.ref), way.tags.get("ref", "")))


# --------------------------------------------------------------------------------------------
# route
# --------------------------------------------------------------------------------------------
@dataclass
class Edge:
    to: int
    length: float
    way: int


def _route(
    main: list[Way], start: LonLat, end: LonLat, snap_max_m: float
) -> tuple[list[int], list[int], dict[int, LonLat]]:
    """Directed shortest path: node ids, the way of each edge, and every node's lon/lat."""
    crs = geo.metric_crs(*start)
    pos: dict[int, LonLat] = {}
    for w in main:
        pos.update(zip(w.nodes, w.coords, strict=True))
    ids = list(pos)
    xy = np.column_stack(
        geo.lonlat_to_xy(
            crs, np.array([pos[i][0] for i in ids]), np.array([pos[i][1] for i in ids])
        )
    )
    xy_of = dict(zip(ids, map(tuple, xy), strict=True))

    adj: dict[int, list[Edge]] = defaultdict(list)
    for w in main:
        d = _oneway(w.tags)
        for a, b in zip(w.nodes[:-1], w.nodes[1:], strict=True):
            length = math.dist(xy_of[a], xy_of[b])
            if d >= 0:
                adj[a].append(Edge(b, length, w.id))
            if d <= 0:
                adj[b].append(Edge(a, length, w.id))

    def nearest(p: LonLat) -> list[tuple[float, int]]:
        """Nodes within the snap distance, nearest first (at most ``SNAP_CANDIDATES``)."""
        q = np.array(geo.lonlat_to_xy(crs, p[0], p[1])).reshape(1, 2)
        dist = np.linalg.norm(xy - q, axis=1)
        order = np.argsort(dist, kind="stable")[:SNAP_CANDIDATES]
        near = [(float(dist[k]), ids[int(k)]) for k in order if dist[k] <= snap_max_m]
        if not near:
            raise OsmError(
                f"point {p} is {dist.min():.0f} m from the corridor road (limit {snap_max_m:g} m)"
            )
        return near

    def dijkstra(src: int) -> tuple[dict[int, float], dict[int, tuple[int, int]]]:
        best = {src: 0.0}
        prev: dict[int, tuple[int, int]] = {}
        heap = [(0.0, src)]
        while heap:
            dcur, u = heapq.heappop(heap)
            if dcur > best.get(u, math.inf):
                continue
            for e in adj[u]:
                nd = dcur + e.length
                if nd < best.get(e.to, math.inf):
                    best[e.to] = nd
                    prev[e.to] = (u, e.way)
                    heapq.heappush(heap, (nd, e.to))
        return best, prev

    # The nearest node can sit on the opposite carriageway or a dead end, so try the nearest few
    # and keep the connected pair that is closest to the points that were asked for.
    starts, ends = nearest(start), nearest(end)
    chord = math.dist(geo.lonlat_to_xy(crs, *start), geo.lonlat_to_xy(crs, *end))
    chosen: tuple[float, int, int, dict[int, tuple[int, int]]] | None = None
    for d_src, src in starts:
        if chosen is not None and d_src >= chosen[0]:
            break
        best, prev = dijkstra(src)
        for d_dst, dst in ends:
            # a route much shorter than the straight line between the asked points means the snapped
            # nodes are not the ones requested (for example a backwards request on a one-way road)
            if (
                dst in best
                and best[dst] >= MIN_ROUTE_RATIO * chord
                and (chosen is None or d_src + d_dst < chosen[0])
            ):
                chosen = (d_src + d_dst, src, dst, prev)
    if chosen is None:
        raise OsmError(
            "no connected route between the start and end points along the corridor ways"
        )
    _, src, dst, prev = chosen
    nodes: list[int] = [dst]
    ways_of_edges: list[int] = []
    while nodes[-1] != src:
        u, way_id = prev[nodes[-1]]
        nodes.append(u)
        ways_of_edges.append(way_id)
    return nodes[::-1], ways_of_edges[::-1], pos


# --------------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OsmCorridor:
    centreline: gpd.GeoDataFrame
    features: dict[str, Any]


def _mode(values: list[tuple[Any, float]]) -> Any:
    """Most common value, weighted by length; ``None`` entries are ignored."""
    acc: dict[Any, float] = defaultdict(float)
    for v, wt in values:
        if v is not None:
            acc[v] += wt
    return max(acc, key=acc.__getitem__) if acc else None


def _width_profile(
    edge_ways: list[int],
    seg: np.ndarray,
    cum: np.ndarray,
    per_way: dict[int, Way],
    c: Any,
) -> list[list[float]]:
    """``[[start_m, end_m, width_m], ...]`` along the route.

    A way's width is its ``width`` tag, else ``lanes`` times the lane width; ways with neither take the
    length-weighted mean of the others (or the default lanes times the lane width if none has a tag). One width for a
    whole corridor would be wrong where it changes, for example from a 2-lane road to a 4-lane expressway.
    """
    widths: list[float | None] = []
    for w in edge_ways:
        tags = per_way[w].tags
        v = _num(tags.get("width"))
        lanes = _num(tags.get("lanes"))
        widths.append(v if v else (lanes * c.lane_width_m.value if lanes else None))
    known = [(v, ln) for v, ln in zip(widths, seg, strict=True) if v is not None]
    fallback = (
        sum(v * ln for v, ln in known) / sum(ln for _, ln in known)
        if known
        else c.default_lanes.value * c.lane_width_m.value
    )
    out: list[list[float]] = []
    for k, v in enumerate(widths):
        w = round(float(fallback if v is None else v), 2)
        a, b = float(cum[k]), float(cum[k + 1])
        if out and out[-1][2] == w:
            out[-1][1] = b
        else:
            out.append([a, b, w])
    return out


def _junctions(
    ways: dict[int, Way],
    chain: list[int],
    xy: np.ndarray,
    cum: np.ndarray,
    crs: Any,
    pos: dict[int, LonLat],
    cfg: Config,
) -> list[dict[str, Any]]:
    c = cfg.pipeline.osm
    at = {n: i for i, n in enumerate(chain)}
    arms: dict[int, list[tuple[np.ndarray, bool, str]]] = defaultdict(
        list
    )  # chain index -> (vector, is_link, highway class)
    for w in ways.values():
        if (
            w.tags["highway"] in c.skip_junction_highways
            or w.tags.get("service") in c.skip_service_types
        ):
            continue
        for k, n in enumerate(w.nodes):
            i = at.get(n)
            if i is None or i == 0 or i == len(chain) - 1:
                continue
            neighbours = [w.nodes[j] for j in (k - 1, k + 1) if 0 <= j < len(w.nodes)]
            for m in neighbours:
                if m in (chain[i - 1], chain[i + 1]) or m == n:
                    continue
                mx = np.array(geo.lonlat_to_xy(crs, *w.coords[w.nodes.index(m)]))
                arms[i].append((mx - xy[i], w.tags["highway"].endswith("_link"), w.tags["highway"]))
    out: list[dict[str, Any]] = []
    for i in sorted(arms):
        t = xy[i + 1] - xy[i - 1]
        t = t / np.linalg.norm(t)
        # an at-grade junction with a public road; slip roads and service-road access are not (ADR-017)
        signed = [(v, h) for v, link, h in arms[i] if not link and h in c.signed_junction_highways]
        sides = {"L" if t[0] * v[1] - t[1] * v[0] > 0 else "R" for v, _ in signed}
        classes = {h for _, _, h in arms[i]}
        if out and cum[i] - out[-1]["ch_m"] <= c.junction_merge_m:
            prev = out[-1]
            prev["_sides"] |= sides
            prev["_classes"] |= classes
            continue
        out.append({"ch_m": float(cum[i]), "_i": i, "_sides": sides, "_classes": classes, "_t": t})
    feats = []
    for j in out:
        sides = j.pop("_sides")
        classes = j.pop("_classes")
        if (
            not sides
        ):  # only slip roads, service roads or classes outside the list: no junction warning sign
            j.pop("_t"), j.pop("_i")
            continue
        # IRC:67 Fig. 15.x: a road joining from one side is a side-road junction for traffic on the corridor;
        # the T-junction sign is for traffic whose own road ends, which never applies along the corridor.
        kind = "cross_road" if len(sides) == 2 else "side_road"
        t, i = j.pop("_t"), j.pop("_i")
        side = None if len(sides) == 2 else next(iter(sides))
        nudge = (
            np.zeros(2)
            if side is None
            else 2.0 * np.array([-t[1], t[0]] if side == "L" else [t[1], -t[0]])
        )
        lon, lat = geo.xy_to_lonlat(crs, xy[i, 0] + nudge[0], xy[i, 1] + nudge[1])
        feats.append(
            {
                "type": "junction",
                "junction_type": kind,
                "ch_m": j["ch_m"],
                "lonlat": [float(lon), float(lat)],
                "side": side,
                "arm_classes": sorted(classes),
            }
        )
    return feats


def build_corridor(doc: dict[str, Any], corridor: Corridor, cfg: Config) -> OsmCorridor:
    """The centreline and S11 features of ``corridor`` from an Overpass response."""
    osm = corridor.osm
    if osm is None or osm.start_lonlat is None or osm.end_lonlat is None:
        raise OsmError("the corridor needs an osm block with start_lonlat and end_lonlat")
    c = cfg.pipeline.osm
    ways = _parse_ways(doc)
    main = [w for w in ways.values() if _is_main(w, osm)]
    if not main:
        raise OsmError(f"no OSM ways found for {osm.ref or osm.way_ids}")
    nodes, edge_ways, pos = _route(main, osm.start_lonlat, osm.end_lonlat, c.snap_max_m)
    lonlat = np.array([pos[n] for n in nodes])
    crs = geo.metric_crs(float(lonlat[0, 0]), float(lonlat[0, 1]))
    x, y = geo.lonlat_to_xy(crs, lonlat[:, 0], lonlat[:, 1])
    xy = np.column_stack([x, y])
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    line = LineString(xy)

    # road attributes, weighted by the length driven on each way
    per_way = {i: ways[i] for i in set(edge_ways)}
    weight: defaultdict[int, float] = defaultdict(float)
    for w, ln in zip(edge_ways, seg, strict=True):
        weight[w] += float(ln)
    lanes = _mode(
        [
            (int(v) if (v := _num(per_way[i].tags.get("lanes"))) else None, wt)
            for i, wt in weight.items()
        ]
    )
    speed = _mode([(_num(per_way[i].tags.get("maxspeed")), wt) for i, wt in weight.items()])
    profile = _width_profile(edge_ways, seg, cum, per_way, c)
    width = sum((b - a) * w for a, b, w in profile) / max(cum[-1], 1e-9)
    hway = _mode([(per_way[i].tags["highway"], wt) for i, wt in weight.items()])
    surface = _mode([(per_way[i].tags.get("surface"), wt) for i, wt in weight.items()])
    way_ids: list[int] = []
    for w in edge_ways:
        if not way_ids or way_ids[-1] != w:
            way_ids.append(w)
    longest = max(weight, key=weight.__getitem__)
    row = {
        "corridor_id": corridor.id,
        "length_m": float(cum[-1]),
        "osm_way_ids": way_ids,
        "carriageway_width_m": float(width),
        "width_profile": json.dumps(profile),
        "lanes": None if lanes is None else int(lanes),
        "maxspeed_kmh": speed,
        "highway_class": c.highway_class_map.get(hway, corridor.highway_class),
    }
    centreline = gpd.GeoDataFrame(
        {k: [v] for k, v in row.items()} | {"geometry": [LineString(lonlat)]}, crs=CRS_WGS84
    )
    centreline = centreline[
        [*(col.name for col in columns("centreline") if col.name != "geometry"), "geometry"]
    ]

    feats: list[dict[str, Any]] = _junctions(ways, nodes, xy, cum, crs, pos, cfg)

    # bridges: contiguous edges of bridge ways
    run: tuple[float, float, int] | None = None
    bridges = []
    for k, w in enumerate(edge_ways):
        if ways[w].tags.get("bridge") not in BRIDGE_NO:
            run = (run[0], float(cum[k + 1]), w) if run else (float(cum[k]), float(cum[k + 1]), w)
        elif run:
            bridges.append(run)
            run = None
    if run:
        bridges.append(run)
    for s0, s1, w in bridges:
        p = geo.point_at(line, (s0 + s1) / 2)
        lon, lat = geo.xy_to_lonlat(crs, p.x, p.y)
        feats.append(
            {
                "type": "bridge",
                "ch_start_m": s0,
                "ch_end_m": s1,
                "lonlat": [float(lon), float(lat)],
                "osm_way_id": w,
            }
        )

    # schools, level crossings and water near the road
    for el in doc.get("elements", []):
        tags = el.get("tags", {})
        kind = (
            "school" if tags.get("amenity") == "school"
            else "level_crossing" if tags.get("railway") == "level_crossing"
            else "water" if tags.get("natural") == "water" or "waterway" in tags
            else None
        )  # fmt: skip
        if kind is None or (el["type"] == "way" and "highway" in tags):
            continue
        g = _element_geometry(el)
        if g is None:
            continue
        gx = shapely_to_xy(g, crs)
        # a school is placed at its centre, water and crossings at their point closest to the road
        point = gx.centroid if kind == "school" else nearest_points(gx, line)[0]
        ch, off, _ = geo.locate(line, Point(point.x, point.y))
        limit = {
            "school": c.school_search_m,
            "level_crossing": c.level_crossing_snap_m,
            "water": c.water_search_m,
        }[kind]
        if off > limit:
            continue
        lon, lat = geo.xy_to_lonlat(crs, point.x, point.y)
        feats.append(
            {
                "type": kind,
                "ch_m": float(ch),
                "lonlat": [float(lon), float(lat)],
                "osm_id": f"{el['type']}/{el['id']}",
            }
        )

    feats.sort(
        key=lambda f: (f.get("ch_m", f.get("ch_start_m", 0.0)), f["type"], f.get("osm_id", ""))
    )
    way_tags = ways[longest].tags
    return OsmCorridor(
        centreline,
        {
            "features": feats,
            "way": {
                "id": longest,
                "highway": hway,
                "ref": way_tags.get("ref"),
                "lanes": lanes,
                "maxspeed": speed,
                "surface": surface,
                "width": _num(way_tags.get("width")),
            },
        },
    )


def shapely_to_xy(g: BaseGeometry, crs: Any) -> BaseGeometry:
    """A lon/lat geometry transformed to the metric CRS."""
    from shapely.ops import transform

    return transform(
        lambda lo, la, z=None: geo.lonlat_to_xy(crs, np.asarray(lo), np.asarray(la)), g
    )


def load_corridor(
    corridor: Corridor,
    cfg: Config,
    cache_dir: Path,
    *,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> OsmCorridor:
    """Fetch (or read from the cache) and build the corridor."""
    if corridor.osm is None:
        raise OsmError(f"corridor {corridor.id!r} has no osm block")
    query = build_query(corridor.osm, cfg)
    return build_corridor(
        fetch_overpass(query, cache_dir, cfg, client=client, sleep=sleep), corridor, cfg
    )


# --------------------------------------------------------------------------------------------
# the road a GPS track follows (uploaded videos; ADR-018)
# --------------------------------------------------------------------------------------------
ROAD_CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary")


def longest_run(flags: list[bool], max_gap: int) -> tuple[int, int] | None:
    """``(first, last)`` index of the longest stretch of ``True`` that tolerates gaps of up to ``max_gap`` ``False``."""
    best: tuple[int, int] | None = None
    start = last = None
    for i, f in enumerate(flags):
        if not f:
            continue
        if start is None or i - last - 1 > max_gap:  # type: ignore[operator]
            start = i
        last = i
        if best is None or last - start > best[1] - best[0]:
            best = (start, last)
    return best


def infer_road(
    points: list[LonLat],
    cfg: Config,
    cache_dir: Path,
    *,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    near_m: float = 20.0,
    min_share: float = 0.3,
    min_run_m: float = 500.0,
    ref: str | None = None,
) -> tuple[OsmRef, str]:
    """The road a GPS track follows: its OSM ``ref``, the part of the track on it, and its highway class.

    Up to 40 points sampled along the track are matched to classified highway ways within ``near_m``; the road is
    the ``ref`` found at the most sampled points (or ``ref`` when the caller names it). Real drives leave and join
    highways, so start and end are the ends of the longest stretch of the track on that road (gaps of up to about
    300 m tolerated, for flyovers and junctions); frames outside it are later dropped as off the corridor.
    ``OsmError`` when no road is found, it covers under ``min_share`` of the samples, or the stretch is shorter
    than ``min_run_m``: the caller then names the road."""
    step = max(1, len(points) // 40)
    pts = points[::step]
    if len(pts) < 2:
        raise OsmError("the track has fewer than two points")
    classes = "|".join(ROAD_CLASSES)
    parts = "".join(
        f'way(around:{near_m:.0f},{lat:.6f},{lon:.6f})["highway"~"^({classes})(_link)?$"];'
        for lon, lat in pts
    )
    query = f"[out:json][timeout:{cfg.pipeline.osm.timeout_s}];({parts});out body geom;"
    doc = fetch_overpass(query, cache_dir, cfg, client=client, sleep=sleep)
    ways = [w for w in _parse_ways(doc).values() if not w.tags["highway"].endswith("_link")]
    if not ways:
        raise OsmError(
            "no classified road (motorway to tertiary) runs along the track; name the road instead"
        )
    crs = geo.metric_crs(*pts[0])
    lines = [
        (w, LineString([geo.lonlat_to_xy(crs, *c) for c in w.coords]))
        for w in ways
        if len(w.coords) >= 2
    ]
    pattern = (lambda r: ref_matches(ref, r)) if ref else None
    hits: dict[str, int] = defaultdict(int)
    for lon, lat in pts:
        p = Point(geo.lonlat_to_xy(crs, lon, lat))
        for r in {w.tags.get("ref", "") for w, ln in lines if ln.distance(p) <= near_m} - {""}:
            hits[r] += 1
    if pattern is not None:
        hits = defaultdict(int, {r: n for r, n in hits.items() if pattern(r)})
    if not hits:
        raise OsmError(
            f"no road tagged {ref!r} runs along the track"
            if ref
            else "the roads along the track carry no ref tag in OpenStreetMap; name the road instead"
        )
    best, n = max(hits.items(), key=lambda kv: (kv[1], kv[0]))
    if not ref and n / len(pts) < min_share:
        raise OsmError(
            f"the track does not stay on one road (best: {best} at {n} of {len(pts)} points); name the road instead"
        )
    on_lines = [ln for w, ln in lines if w.tags.get("ref", "") == best]
    xy = [geo.lonlat_to_xy(crs, lon, lat) for lon, lat in points]
    flags = [min(ln.distance(Point(p)) for ln in on_lines) <= near_m for p in xy]
    seg = [0.0, *(math.dist(xy[i - 1], xy[i]) for i in range(1, len(xy)))]
    mean_step = max(sum(seg) / max(len(seg) - 1, 1), 1e-6)
    run = longest_run(flags, max_gap=max(3, round(300.0 / mean_step)))
    if run is None or sum(seg[run[0] + 1 : run[1] + 1]) < min_run_m:
        raise OsmError(
            f"the track stays on {best} for less than {min_run_m:.0f} m; name the road instead"
        )
    klass = next(w.tags["highway"] for w, _ in lines if w.tags.get("ref", "") == best)
    hc = cfg.pipeline.osm.highway_class_map.get(klass, klass)
    return OsmRef(
        ref=best.split(";")[0].strip(), start_lonlat=points[run[0]], end_lonlat=points[run[1]]
    ), hc
