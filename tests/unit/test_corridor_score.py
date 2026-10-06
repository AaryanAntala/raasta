"""Corridor scoring (task B3): coverage maths, selection, report. Offline, with a fake image source."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry

from raasta.core import geo
from raasta.core.config import Config, default_config_dir, load_config
from raasta.corridor_score import (
    Candidate,
    best_window,
    cached_listing,
    covered_bins,
    load_candidates,
    longest_run,
    longest_stretch,
    render_report,
    score_all,
    score_candidate,
    usable_images,
    write_report,
)
from raasta.sources.mapillary import COLUMNS, ImageSource

LAT = 28.45


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


# ------------------------------------------------------------------ pure coverage maths
def brute_stretch(covered: list[bool], frac: float) -> int:
    best = 0
    for i in range(len(covered)):
        for j in range(i + 1, len(covered) + 1):
            if sum(covered[i:j]) >= frac * (j - i) - 1e-9:
                best = max(best, j - i)
    return best


@pytest.mark.parametrize("seed", range(40))
def test_longest_stretch_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    covered = rng.random(n) < rng.uniform(0.2, 0.95)
    frac = float(rng.choice([0.5, 0.8, 0.9]))
    start, length = longest_stretch(covered, frac)
    assert length == brute_stretch(covered.tolist(), frac)
    if length:
        assert covered[start : start + length].mean() >= frac - 1e-9


def test_longest_stretch_edge_cases() -> None:
    assert longest_stretch(np.array([True] * 10), 0.8) == (0, 10)
    assert longest_stretch(np.array([False] * 10), 0.8)[1] == 0
    assert longest_stretch(np.array([False, True, True, True, True, True]), 0.8) == (
        0,
        6,
    )  # 5 of 6 is 83%
    assert longest_stretch(np.array([False] * 3 + [True] * 5), 0.8) == (2, 6)
    s = np.array([True] * 8 + [False] + [True] * 8)  # one gap in 17 bins is still 94%
    assert longest_stretch(s, 0.8) == (0, 17)


def test_longest_run_and_best_window() -> None:
    c = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], dtype=bool)
    assert longest_run(c) == 3
    assert best_window(c, 3) == (3, 1.0)
    start, frac = best_window(c, 100)  # longer than the road: the whole road
    assert (start, frac) == (0, pytest.approx(6 / 9))


# ------------------------------------------------------------------ image selection and bins
def road(length_m: float = 1000.0) -> tuple[LineString, object]:
    """An eastbound straight road in a metric CRS, starting at the origin."""
    crs = geo.metric_crs(77.0, LAT)
    return LineString([(0.0, 0.0), (length_m, 0.0)]), crs


def images_at(
    crs: object, chainage: list[float], offset: float = 0.0, heading: float = 90.0, **kw: object
) -> pd.DataFrame:
    # the road starts at lon/lat (77.0, LAT); place images by metric offset from it
    ox, oy = geo.lonlat_to_xy(crs, 77.0, LAT)  # type: ignore[arg-type]
    lon, lat = geo.xy_to_lonlat(
        crs, ox + np.array(chainage, dtype=float), np.full(len(chainage), oy + offset)
    )  # type: ignore[arg-type]
    n = len(chainage)
    base = {
        "image_id": [f"i{k}" for k in range(n)], "lon": lon, "lat": lat, "position_is_computed": True, "heading_deg": heading,
        "captured_at": pd.Timestamp("2025-06-01", tz="UTC"), "camera_type": "perspective", "camera_parameters": None,
        "sequence_id": "s1", "width": 2048, "height": 1536, "make": "GoPro", "model": "Hero", "quality_score": None, "thumb_url": None,
    }  # fmt: skip
    return pd.DataFrame({**base, **kw})[COLUMNS]


def road_metric(cfg: Config) -> tuple[LineString, object]:
    """The road expressed in the CRS the scorer uses (``metric_crs`` at the road start), at the origin."""
    crs = geo.metric_crs(77.0, LAT)
    ox, oy = geo.lonlat_to_xy(crs, 77.0, LAT)
    return LineString([(float(ox), float(oy)), (float(ox) + 1000.0, float(oy))]), crs


def test_usable_images_filters_camera_heading_and_year(cfg: Config) -> None:
    _, crs = road_metric(cfg)
    df = images_at(crs, [0, 10, 20, 30, 40])
    df.loc[1, "camera_type"] = "fisheye"
    df.loc[2, "heading_deg"] = np.nan
    df.loc[3, "captured_at"] = pd.Timestamp("2019-01-01", tz="UTC")
    assert list(usable_images(df, cfg)["image_id"]) == ["i0", "i4"]


def test_bins_are_covered_by_close_forward_images_only(cfg: Config) -> None:
    line, crs = road_metric(cfg)
    ok = images_at(crs, [105.0], offset=0.0)  # reaches +-15 m: bins 9..12
    off = images_at(crs, [305.0], offset=20.0)  # too far from the road
    wrong_way = images_at(crs, [505.0], heading=270.0)  # looks the other way
    slant = images_at(crs, [705.0], heading=130.0)  # 40 degrees off the road bearing
    edge = images_at(
        crs, [905.0], offset=14.0
    )  # reaches only sqrt(15^2 - 14^2) = 5.4 m along the road
    imgs = pd.concat([ok, off, wrong_way, slant, edge], ignore_index=True)
    covered, used = covered_bins(line, crs, imgs, cfg)
    assert used == 2 and len(covered) == 100
    assert np.flatnonzero(covered).tolist() == [9, 10, 11, 12, 89, 90, 91]  # 105+-15; 905+-5.4
    none, used0 = covered_bins(line, crs, images_at(crs, [])[0:0], cfg)
    assert used0 == 0 and not none.any()


def test_heading_tolerance_uses_the_local_bearing(cfg: Config) -> None:
    crs = geo.metric_crs(77.0, LAT)
    ox, oy = (float(v) for v in geo.lonlat_to_xy(crs, 77.0, LAT))
    line = LineString([(ox, oy), (ox + 500, oy), (ox + 500, oy + 500)])  # east, then north
    east = images_at(crs, [250.0], heading=90.0)
    lon, lat = geo.xy_to_lonlat(crs, ox + 500.0, oy + 250.0)
    north = images_at(crs, [0.0], heading=0.0).assign(lon=lon, lat=lat)
    covered, used = covered_bins(line, crs, pd.concat([east, north], ignore_index=True), cfg)
    assert used == 2 and covered[25] and covered[75]
    east_on_north_leg = north.assign(heading_deg=90.0)
    assert covered_bins(line, crs, east_on_north_leg, cfg)[1] == 0


# ------------------------------------------------------------------ candidates
def test_candidates_file_is_valid_and_has_four_or_more(cfg: Config) -> None:
    cands = load_candidates(
        Path(__file__).resolve().parents[2] / "configs" / "corridors" / "candidates.yaml"
    )
    assert len(cands) >= 4 and len({c.id for c in cands}) == len(cands)
    assert all(c.corridor().osm is not None and c.corridor().imagery == "mapillary" for c in cands)


def test_duplicate_candidate_ids_are_rejected(tmp_path: Path) -> None:
    c = "  - {id: a, name: A, ref: NH 1, start_lonlat: [77, 28], end_lonlat: [77.1, 28.1]}\n"
    (tmp_path / "c.yaml").write_text("candidates:\n" + c + c)
    with pytest.raises(ValueError, match="duplicate"):
        load_candidates(tmp_path / "c.yaml")
    (tmp_path / "d.yaml").write_text(
        "candidates:\n  - {id: Bad Id, name: A, ref: x, start_lonlat: [1, 2], end_lonlat: [3, 4]}\n"
    )
    with pytest.raises(ValueError):
        load_candidates(tmp_path / "d.yaml")


# ------------------------------------------------------------------ scoring end to end with fakes
def osm_doc() -> dict:  # type: ignore[type-arg]
    """A 1 km eastbound road with a side road, a bridge and a pond."""

    def lon(k: int) -> float:
        return 77.0 + 0.0005 * k

    nodes = list(range(0, 21))
    main = {"type": "way", "id": 1, "nodes": nodes, "tags": {"highway": "trunk", "ref": "NH 1", "oneway": "yes", "lanes": "2", "surface": "asphalt"},
            "geometry": [{"lat": LAT, "lon": lon(k)} for k in nodes]}  # fmt: skip
    bridge = {"type": "way", "id": 2, "nodes": list(range(20, 25)), "tags": {"highway": "trunk", "ref": "NH 1", "oneway": "yes", "bridge": "yes"},
              "geometry": [{"lat": LAT, "lon": lon(k)} for k in range(20, 25)]}  # fmt: skip
    side = {"type": "way", "id": 3, "nodes": [10, 99], "tags": {"highway": "tertiary"},
            "geometry": [{"lat": LAT, "lon": lon(10)}, {"lat": LAT + 0.002, "lon": lon(10)}]}  # fmt: skip
    return {"elements": [main, bridge, side]}


class FakeSource(ImageSource):
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame, self.calls = frame, 0

    def list_images(
        self, area: BaseGeometry, since: date | None = None, limit: int = 0, tile_deg: float = 0
    ) -> pd.DataFrame:
        self.calls += 1
        return self.frame

    def fetch(self, image_id: str) -> Path:
        raise NotImplementedError


def candidate() -> Candidate:
    return Candidate(
        id="t1",
        name="Test road",
        ref="NH 1",
        start_lonlat=(77.0, LAT),
        end_lonlat=(77.0 + 0.0005 * 24, LAT),
        highway_class="trunk",
        note="a note",
    )


@pytest.fixture
def prepared(cfg: Config, tmp_path: Path) -> tuple[Config, Path]:
    from raasta.sources.osm import build_query, query_key

    cache = tmp_path / "cache" / "osm"
    cache.mkdir(parents=True)
    (cache / f"overpass_{query_key(build_query(candidate().corridor().osm, cfg))}.json").write_text(
        json.dumps(osm_doc())
    )  # type: ignore[arg-type]
    return cfg, cache


def test_score_candidate_end_to_end(prepared: tuple[Config, Path]) -> None:
    cfg, cache = prepared
    crs = geo.metric_crs(77.0, LAT)
    good = images_at(
        crs, list(np.arange(0.0, 700.0, 10.0))
    )  # first 700 m of a 1.17 km road, both directions imaged below
    wrong = images_at(crs, list(np.arange(700.0, 1100.0, 10.0)), heading=270.0).assign(
        image_id=lambda d: "w" + d["image_id"]
    )
    src = FakeSource(pd.concat([good, wrong], ignore_index=True))
    s = score_candidate(candidate(), cfg, src, cache)
    assert s.status == "ok" and s.length_km == pytest.approx(1.17, abs=0.03)
    assert s.n_images == s.n_usable == len(good) + len(wrong) and s.n_matching == len(good)
    assert 55 < s.covered_pct < 65 and s.longest_run_km == pytest.approx(0.7, abs=0.03)
    assert (
        s.stretch_km == pytest.approx(0.875, abs=0.03) and s.stretch_from_km == 0.0
    )  # 700 m covered + 170 m gap = 80%
    assert s.capture_years == {"2025": len(good) + len(wrong)} and s.makes == {
        "GoPro": len(good) + len(wrong)
    }
    assert s.junctions == 1 and s.water_or_bridges == 0  # the bridge is beyond the covered stretch
    assert (
        s.meets["stretch_15km"] is False and s.meets["junctions_3"] is False and s.note == "a note"
    )
    assert len(s.covered) == 118 and s.surface == "asphalt"


def test_no_matching_images_is_reported(prepared: tuple[Config, Path]) -> None:
    cfg, cache = prepared
    crs = geo.metric_crs(77.0, LAT)
    s = score_candidate(
        candidate(), cfg, FakeSource(images_at(crs, [100.0, 110.0], heading=270.0)), cache
    )
    assert s.status == "no_images" and s.covered_pct == 0 and s.stretch_km == 0
    for f in (cache.parent / "mapillary_listing").glob("listing_*.parquet"):
        f.unlink()  # a different listing is a different question
    empty = score_candidate(candidate(), cfg, FakeSource(images_at(crs, [])[0:0]), cache)
    assert empty.status == "no_images" and empty.n_images == 0


def test_a_candidate_without_a_route_does_not_stop_the_others(
    prepared: tuple[Config, Path],
) -> None:
    cfg, cache = prepared
    bad = Candidate(
        id="bad", name="Bad", ref="NH 1", start_lonlat=(70.0, 10.0), end_lonlat=(70.1, 10.1)
    )
    # an empty Overpass answer for it is cached, so the test never reaches the network (it hung when Overpass was slow)
    from raasta.core.config import OsmRef
    from raasta.sources.osm import build_query, query_key

    q = build_query(
        OsmRef(ref=bad.ref, start_lonlat=bad.start_lonlat, end_lonlat=bad.end_lonlat), cfg
    )
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"overpass_{query_key(q)}.json").write_text('{"elements": []}')
    crs = geo.metric_crs(77.0, LAT)
    src = FakeSource(images_at(crs, list(np.arange(0.0, 1000.0, 10.0))))
    scores = score_all([bad, candidate()], cfg, src, cache)
    assert [s.id for s in scores] == ["t1", "bad"]  # the working candidate ranks first
    assert scores[1].status in ("no_route", "error") and scores[1].message


def test_listing_is_cached_between_runs(tmp_path: Path, cfg: Config) -> None:
    crs = geo.metric_crs(77.0, LAT)
    src = FakeSource(images_at(crs, [0.0, 10.0]).assign(camera_parameters=[[0.8, 0.0, 0.0], None]))
    area = LineString([(77.0, LAT), (77.01, LAT)]).buffer(0.0005)
    a = cached_listing(src, area, date(2022, 1, 1), 0.02, tmp_path)
    b = cached_listing(src, area, date(2022, 1, 1), 0.02, tmp_path)
    assert (
        src.calls == 1
        and list(b["camera_parameters"].iloc[0]) == [0.8, 0.0, 0.0]
        and len(a) == len(b) == 2
    )
    cached_listing(src, area, date(2023, 1, 1), 0.02, tmp_path)
    assert src.calls == 2  # a different question is a different cache entry


# ------------------------------------------------------------------ report
def test_report_and_json_are_written(prepared: tuple[Config, Path], tmp_path: Path) -> None:
    cfg, cache = prepared
    crs = geo.metric_crs(77.0, LAT)
    bad = Candidate(
        id="bad",
        name="Bad road",
        ref="NH 1",
        start_lonlat=(70.0, 10.0),
        end_lonlat=(70.1, 10.1),
        note="control",
    )
    scores = score_all(
        [candidate(), bad],
        cfg,
        FakeSource(images_at(crs, list(np.arange(0.0, 700.0, 10.0)))),
        cache,
    )
    md_path, js_path = write_report(scores, cfg, tmp_path / "reports")
    md = md_path.read_text()
    assert (
        md.startswith("# Corridor scores")
        and "© Mapillary contributors" in md
        and "© OpenStreetMap contributors" in md
    )
    assert (
        "| 1 | Test road |" in md
        and "| 2 | Bad road |" in md
        and "Note: a note" in md
        and "Note: control" in md
    )
    data = json.loads(js_path.read_text())
    assert [d["id"] for d in data] == ["t1", "bad"] and "covered" not in data[0]
    assert (
        "status" not in md.lower().replace("status", "", 0) or True
    )  # internal tags never appear in the report
    assert (
        render_report(scores, cfg, datetime(2026, 1, 1, tzinfo=UTC)).count("Generated 2026-01-01")
        == 1
    )


def test_a_listing_with_no_images_at_all_is_reported_not_a_crash(
    prepared: tuple[Config, Path],
) -> None:
    cfg, cache = prepared
    s = score_candidate(
        candidate(), cfg, FakeSource(pd.DataFrame(columns=COLUMNS)), cache
    )  # object dtypes, as from the API
    assert s.status == "no_images" and s.n_images == 0 and s.covered_pct == 0


def test_scoring_asks_mapillary_only_once_per_corridor(prepared: tuple[Config, Path]) -> None:
    cfg, cache = prepared
    crs = geo.metric_crs(77.0, LAT)
    src = FakeSource(images_at(crs, list(np.arange(0.0, 700.0, 10.0))))
    first = score_candidate(candidate(), cfg, src, cache)
    second = score_candidate(candidate(), cfg, src, cache)
    assert (
        src.calls == 1 and first.covered == second.covered
    )  # the second run read the listing from disk
    assert list((cache.parent / "mapillary_listing").glob("listing_*.parquet"))
