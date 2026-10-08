"""OSM fetcher and corridor builder, offline with a hand-made Overpass response (task B1)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from raasta.core.config import Config, Corridor, OsmRef, default_config_dir, load_config
from raasta.sources.osm import (
    OsmError,
    build_corridor,
    build_query,
    fetch_overpass,
    load_corridor,
    query_key,
    ref_matches,
    ref_pattern,
)
from raasta.stages.s11_geometry import build_features

LAT = 28.45
STEP = 0.0005  # about 49 m of longitude at this latitude


def lon(k: int) -> float:
    return 77.0 + STEP * (k - 1)


def way(
    wid: int, nodes: list[int], coords: list[tuple[float, float]], **tags: str
) -> dict[str, Any]:
    return {
        "type": "way", "id": wid, "nodes": nodes, "tags": tags,
        "geometry": [{"lat": la, "lon": lo} for lo, la in coords],
    }  # fmt: skip


def road() -> dict[str, Any]:
    """Eastbound NH 48 (ways 1-2, oneway), a westbound carriageway (way 3) and what lies around them."""
    east1 = way(
        1,
        list(range(1, 11)),
        [(lon(k), LAT) for k in range(1, 11)],
        highway="primary",
        ref="NH 48",
        lanes="3",
        maxspeed="80",
        surface="asphalt",
        oneway="yes",
    )
    east2 = way(
        2,
        list(range(10, 22)),
        [(lon(k), LAT) for k in range(10, 22)],
        highway="primary",
        ref="NH 48",
        lanes="3",
        maxspeed="80",
        oneway="yes",
        bridge="yes",
    )
    west = way(
        3,
        list(range(121, 101, -1)),
        [(lon(k - 100), LAT + 0.0003) for k in range(121, 101, -1)],
        highway="primary",
        ref="NH 48",
        lanes="3",
        oneway="yes",
    )
    t_road = way(
        4, [5, 201], [(lon(5), LAT), (lon(5), LAT + 0.002)], highway="tertiary"
    )  # north of an eastbound road = left
    cross = way(
        5,
        [301, 8, 302],
        [(lon(8), LAT + 0.002), (lon(8), LAT), (lon(8), LAT - 0.002)],
        highway="secondary",
    )
    driveway = way(
        6, [3, 401], [(lon(3), LAT), (lon(3), LAT - 0.0005)], highway="service", service="driveway"
    )
    footway = way(7, [4, 402], [(lon(4), LAT), (lon(4), LAT + 0.0005)], highway="footway")
    ramp = way(
        8, [17, 501], [(lon(17), LAT), (lon(17) + 0.002, LAT - 0.001)], highway="primary_link"
    )
    school = {
        "type": "node",
        "id": 9001,
        "lat": LAT + 0.00036,
        "lon": lon(12),
        "tags": {"amenity": "school"},
    }
    far_school = {
        "type": "node",
        "id": 9002,
        "lat": LAT + 0.006,
        "lon": lon(12),
        "tags": {"amenity": "school"},
    }
    crossing = {
        "type": "node",
        "id": 9003,
        "lat": LAT,
        "lon": lon(15),
        "tags": {"railway": "level_crossing"},
    }
    pond = way(
        9004,
        [],
        [
            (lon(18), LAT - 0.00005),
            (lon(19), LAT - 0.00005),
            (lon(19), LAT - 0.0003),
            (lon(18), LAT - 0.0003),
            (lon(18), LAT - 0.00005),
        ],
        natural="water",
    )
    del pond["nodes"]
    return {
        "elements": [
            east1,
            east2,
            west,
            t_road,
            cross,
            driveway,
            footway,
            ramp,
            school,
            far_school,
            crossing,
            pond,
        ]
    }


def corridor(cfg: Config, start: int = 2, end: int = 20, lat: float = LAT, **kw: Any) -> Corridor:
    osm = OsmRef(ref="NH 48", start_lonlat=(lon(start), lat), end_lonlat=(lon(end), lat), **kw)
    return Corridor(id="test", name="test", imagery="mapillary", highway_class="primary", osm=osm)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


# ------------------------------------------------------------------ query
@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("NH 48", True),
        ("NH48", True),
        ("NH 48;AH 47", True),
        ("AH 47; NH-48", True),
        ("NH 148", False),
        ("SH 48", False),
        ("NH 4", False),
    ],
)
def test_ref_pattern_matches_the_whole_ref(tag: str, expected: bool) -> None:
    assert bool(re.search(ref_pattern("NH 48"), tag)) is expected


@pytest.mark.parametrize("typed", ["nh352", "NH352", "NH 352", "nh 352", "Nh-352"])
def test_a_typed_road_reference_ignores_case_and_spacing(typed: str) -> None:
    assert ref_matches(typed, "NH352") and ref_matches(typed, "NH 352;AH 47")
    assert not ref_matches(typed, "NH 3520") and not ref_matches(typed, "SH 352")


def test_query_contains_ref_bbox_and_feature_clauses(cfg: Config) -> None:
    q = build_query(corridor(cfg).osm, cfg)  # type: ignore[arg-type]
    assert '["ref"~"' in q and "NH ?-?48" in q and "out geom;" in q
    assert 'amenity"="school' in q and "level_crossing" in q and 'natural"="water' in q
    by_id = build_query(OsmRef(way_ids=[1, 2], start_lonlat=(77, 28), end_lonlat=(77.1, 28.1)), cfg)
    assert "way(id:1,2)->.main;" in by_id
    with pytest.raises(OsmError):
        build_query(
            OsmRef(start_lonlat=(77, 28), end_lonlat=(77.1, 28.1)), cfg
        )  # neither ref nor way ids
    assert query_key(q) == query_key(q) != query_key(by_id)


# ------------------------------------------------------------------ fetch
def test_fetch_caches_and_survives_a_bad_endpoint(tmp_path: Path, cfg: Config) -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url.host))
        return httpx.Response(504) if len(calls) == 1 else httpx.Response(200, json=road())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    doc = fetch_overpass("q", tmp_path, cfg, client=client, sleep=lambda s: None)
    assert (
        "elements" in doc and len(calls) == 2 and calls[0] != calls[1]
    )  # the second endpoint answered
    again = fetch_overpass("q", tmp_path, cfg, client=client, sleep=lambda s: None)
    assert again == doc and len(calls) == 2  # served from the cache


def test_fetch_rejects_a_timed_out_answer_and_gives_up(tmp_path: Path, cfg: Config) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"elements": [], "remark": "runtime error: Query timed out"}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(OsmError, match="did not answer"):
        fetch_overpass("q", tmp_path, cfg, client=client, sleep=lambda s: None, retries=1)
    assert not list(tmp_path.glob("overpass_*.json"))  # nothing half-valid is cached


# ------------------------------------------------------------------ route and attributes
def test_centreline_follows_the_travel_direction(cfg: Config) -> None:
    east = build_corridor(road(), corridor(cfg), cfg)
    row = east.centreline.iloc[0]
    assert list(row.osm_way_ids) == [1, 2] and row.length_m == pytest.approx(18 * 48.9, rel=0.02)
    assert (row.lanes, row.maxspeed_kmh, row.highway_class) == (3, 80.0, "primary")
    assert row.carriageway_width_m == pytest.approx(
        10.5
    )  # no width tag: lanes x the lane width in config
    assert (
        east.centreline.geometry.iloc[0].coords[0][0]
        < east.centreline.geometry.iloc[0].coords[-1][0]
    )
    west = build_corridor(road(), corridor(cfg, start=20, end=2, lat=LAT + 0.0003), cfg)
    assert list(west.centreline.iloc[0].osm_way_ids) == [3]  # the westbound carriageway only
    wx = west.centreline.geometry.iloc[0].coords
    assert wx[0][0] > wx[-1][0]


def test_width_tag_beats_lanes(cfg: Config) -> None:
    doc = road()
    for el in doc["elements"]:
        if el["id"] == 1:
            el["tags"]["width"] = "11.2"
        if el["id"] == 2:
            el["tags"]["width"] = "11.2"
    assert build_corridor(doc, corridor(cfg), cfg).centreline.iloc[
        0
    ].carriageway_width_m == pytest.approx(11.2)


def test_unreachable_and_far_points_are_clear_errors(cfg: Config) -> None:
    one_way_only = {"elements": [e for e in road()["elements"] if e["id"] != 3]}  # no westbound way
    with pytest.raises(OsmError, match="no connected route"):
        build_corridor(one_way_only, corridor(cfg, start=15, end=3), cfg)  # cannot drive back
    back = build_corridor(road(), corridor(cfg, start=15, end=3), cfg)  # between the carriageways
    assert list(back.centreline.iloc[0].osm_way_ids) == [3]  # a westbound request gets way 3
    far = Corridor(
        id="t",
        name="t",
        imagery="mapillary",
        highway_class="primary",
        osm=OsmRef(ref="NH 48", start_lonlat=(lon(2), LAT + 0.1), end_lonlat=(lon(20), LAT)),
    )
    with pytest.raises(OsmError, match="from the corridor road"):
        build_corridor(road(), far, cfg)
    with pytest.raises(OsmError, match="no OSM ways"):
        build_corridor({"elements": []}, corridor(cfg), cfg)


# ------------------------------------------------------------------ features
def test_features(cfg: Config) -> None:
    f = build_corridor(road(), corridor(cfg), cfg).features["features"]
    by = lambda t: [x for x in f if x["type"] == t]  # noqa: E731
    junctions = by("junction")
    types = {round(j["ch_m"] / 48.9): j["junction_type"] for j in junctions}
    assert types == {
        3: "side_road",
        6: "cross_road",
    }  # skipped: driveway, footway, and the ramp (a slip road takes no junction warning sign)
    t = next(j for j in junctions if j["junction_type"] == "side_road")
    assert t["arm_classes"] == ["tertiary"]
    assert (
        t["side"] == "L"
        and next(j for j in junctions if j["junction_type"] == "cross_road")["side"] is None
    )
    (bridge,) = by("bridge")
    assert bridge["ch_start_m"] == pytest.approx(8 * 48.9, rel=0.02) and bridge["osm_way_id"] == 2
    assert [s["osm_id"] for s in by("school")] == ["node/9001"]  # the far school is not listed
    assert len(by("level_crossing")) == 1 and len(by("water")) == 1
    assert f == sorted(
        f, key=lambda x: (x.get("ch_m", x.get("ch_start_m")), x["type"], x.get("osm_id", ""))
    )


def test_nearby_arms_merge_into_one_junction(cfg: Config) -> None:
    doc = road()
    doc["elements"].append(
        way(10, [6, 601], [(lon(6), LAT), (lon(6), LAT - 0.002)], highway="unclassified")
    )  # right-hand arm 49 m on
    doc["elements"].append(
        way(11, [5, 602], [(lon(5), LAT), (lon(5), LAT - 0.002)], highway="unclassified")
    )  # same node as the left arm
    j = [
        x
        for x in build_corridor(doc, corridor(cfg), cfg).features["features"]
        if x["type"] == "junction"
    ]
    at_node5 = next(x for x in j if abs(x["ch_m"] - 3 * 48.9) < 20)
    assert at_node5["junction_type"] == "cross_road"  # left and right arms at the same node


def test_features_are_accepted_by_stage_s11(cfg: Config) -> None:
    oc = build_corridor(road(), corridor(cfg), cfg)
    out = build_features(oc.centreline, oc.features, cfg)
    kinds = set(out["type"])
    assert {"junction", "bridge", "school", "level_crossing", "water"} <= kinds
    assert (
        out[out["type"] == "bridge"]["ch_end_m"] > out[out["type"] == "bridge"]["ch_start_m"]
    ).all()
    json.dumps(oc.features)  # plain JSON, so it can be cached or stored


def test_load_corridor_uses_the_cache(tmp_path: Path, cfg: Config) -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=road())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    a = load_corridor(corridor(cfg), cfg, tmp_path, client=client)
    b = load_corridor(corridor(cfg), cfg, tmp_path, client=client)
    assert calls["n"] == 1 and a.features == b.features


# ------------------------------------------------------------------ stages S06 and S11 in real mode
def test_stages_s06_and_s11_run_on_a_real_corridor_from_the_cache(
    cfg: Config, tmp_path: Path
) -> None:
    import pandas as pd

    from raasta.core.artefacts import read_artefact
    from raasta.core.run import RunManager
    from raasta.stages import build_registry

    c = corridor(cfg)
    cfg2 = cfg.model_copy(
        update={"corridors": {**cfg.corridors, "osm_test": c.model_copy(update={"id": "osm_test"})}}
    )
    cache = tmp_path / "cache" / "osm"
    cache.mkdir(parents=True)
    (cache / f"overpass_{query_key(build_query(c.osm, cfg))}.json").write_text(json.dumps(road()))  # type: ignore[arg-type]
    m = RunManager(tmp_path, build_registry(), cfg2, "osm_test")
    m.execute(until_stage="S11")
    cl = read_artefact("centreline", m.run_dir / "S06_centreline")
    feats = pd.DataFrame(read_artefact("geometry_features", m.run_dir / "S11_geometry"))
    assert cl.iloc[0].corridor_id == "osm_test" and cl.iloc[0].length_m > 800
    assert {"junction", "bridge", "school", "level_crossing", "water"} <= set(feats["type"])


# ------------------------------------------------------------------ width profile
def test_width_profile_follows_the_ways(cfg: Config) -> None:
    doc = road()
    for el in doc["elements"]:
        if el["id"] == 1:
            el["tags"]["lanes"] = "2"  # 7.0 m
        if el["id"] == 2:
            el["tags"]["lanes"] = "4"  # 14.0 m
    row = build_corridor(doc, corridor(cfg), cfg).centreline.iloc[0]
    profile = json.loads(row.width_profile)
    assert [w for _, _, w in profile] == [7.0, 14.0]
    assert (
        profile[0][0] == 0.0
        and profile[0][1] == pytest.approx(profile[1][0])
        and profile[1][1] == pytest.approx(row.length_m)
    )
    expected = sum((b - a) * w for a, b, w in profile) / row.length_m
    assert (
        row.carriageway_width_m == pytest.approx(expected) and 7.0 < row.carriageway_width_m < 14.0
    )


def test_a_way_without_lanes_takes_the_mean_of_the_others(cfg: Config) -> None:
    doc = road()
    for el in doc["elements"]:
        if el["id"] == 2:
            del el["tags"]["lanes"]  # way 2 has no lanes tag; way 1 has 3 lanes = 10.5 m
    profile = json.loads(build_corridor(doc, corridor(cfg), cfg).centreline.iloc[0].width_profile)
    assert profile == [[0.0, profile[0][1], 10.5]]  # one run: the unknown way got way 1's width


def test_width_tag_beats_lanes_in_the_profile(cfg: Config) -> None:
    doc = road()
    for el in doc["elements"]:
        if el["id"] == 1:
            el["tags"]["width"] = "9.0"
    widths = [
        w
        for _, _, w in json.loads(
            build_corridor(doc, corridor(cfg), cfg).centreline.iloc[0].width_profile
        )
    ]
    assert widths == [9.0, 10.5]
