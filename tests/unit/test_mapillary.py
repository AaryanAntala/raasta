"""Mapillary client with mocked HTTP (task B2)."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from shapely.geometry import LineString, box

from raasta.sources.mapillary import (
    MAX_BBOX_DEG2,
    MapillarySource,
    area_deg2,
    parse_image,
    split4,
    tile_geometry,
)


def rec(i: int, lon: float = 85.1, lat: float = 25.6, **kw: Any) -> dict[str, Any]:
    d = {
        "id": str(i), "geometry": {"type": "Point", "coordinates": [lon, lat]}, "captured_at": 1_700_000_000_000 + i,
        "compass_angle": 90.0, "camera_type": "perspective", "camera_parameters": [0.8, 0.0, 0.0], "sequence": "s1",
        "width": 2048, "height": 1536, "make": "Apple", "model": "iPhone 13", "quality_score": 0.9,
        "thumb_2048_url": f"https://cdn.example/{i}.jpg",
    }  # fmt: skip
    return {**d, **kw}


def bbox_of(req: httpx.Request) -> tuple[float, float, float, float]:
    w, s, e, n = map(float, req.url.params["bbox"].split(","))
    return w, s, e, n


def source(tmp_path: Path, handler: Any, **kw: Any) -> MapillarySource:
    return MapillarySource(
        tmp_path,
        "tok",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
        **kw,
    )


def test_token_is_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="MAPILLARY_TOKEN"):
        MapillarySource(tmp_path)


def test_tiles_are_small_and_cover_the_area() -> None:
    corridor = LineString([(85.0, 25.0), (85.5, 25.4), (86.2, 25.5)]).buffer(0.02)
    tiles = tile_geometry(corridor)
    assert tiles and all(area_deg2(t) < MAX_BBOX_DEG2 for t in tiles)
    covered = box(*tiles[0])
    for t in tiles[1:]:
        covered = covered.union(box(*t))
    assert covered.buffer(1e-9).contains(corridor)
    assert len(tiles) < len(tile_geometry(corridor.envelope))  # empty corners are skipped


def test_split4_partitions_the_box() -> None:
    parts = split4((0.0, 0.0, 2.0, 1.0))
    assert sum(area_deg2(p) for p in parts) == pytest.approx(2.0) and len(parts) == 4


def test_parse_prefers_computed_position_and_heading() -> None:
    row = parse_image(
        rec(1, computed_geometry={"coordinates": [85.2, 25.7]}, computed_compass_angle=95.0)
    )
    assert (row["lon"], row["lat"], row["heading_deg"], row["position_is_computed"]) == (
        85.2,
        25.7,
        95.0,
        True,
    )
    raw = parse_image(rec(2))
    assert (raw["lon"], raw["heading_deg"], raw["position_is_computed"]) == (85.1, 90.0, False)
    assert parse_image({"id": 3})["lon"] is None  # a record with no geometry does not crash


def test_listing_sends_auth_and_filters_and_dedupes_across_tiles(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return httpx.Response(200, json={"data": [rec(1), rec(2)]})

    src = source(tmp_path, handler)
    area = box(85.0, 25.0, 85.2, 25.15)  # spans several tiles
    df = src.list_images(area, since=date(2022, 1, 1))
    assert len(calls) > 1 and sorted(df["image_id"]) == [
        "1",
        "2",
    ]  # same images from every tile, once each
    q = calls[0].url.params
    assert calls[0].headers["Authorization"] == "OAuth tok"
    assert (
        q["is_pano"] == "false"
        and q["start_captured_at"].startswith("2022-01-01")
        and q["limit"] == "2000"
    )
    assert all(area_deg2(bbox_of(c)) < MAX_BBOX_DEG2 for c in calls)


def test_full_page_is_split_and_asked_again(tmp_path: Path) -> None:
    seen: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        w, s, e, n = map(float, req.url.params["bbox"].split(","))
        seen.append((e - w) * (n - s))
        big = (e - w) * (n - s) > 0.003  # pretend dense imagery truncates the big tile
        return httpx.Response(
            200, json={"data": [rec(i, w + 0.001, s + 0.001) for i in range(3 if big else 1)]}
        )

    src = source(tmp_path, handler)
    df = src.list_images(box(85.0, 25.0, 85.08, 25.08), limit=3)
    assert len(seen) > 1 and min(seen) < max(seen)
    assert len(df) >= 1


def test_retries_then_succeeds_and_gives_up(tmp_path: Path) -> None:
    n = {"c": 0}

    def flaky(req: httpx.Request) -> httpx.Response:
        n["c"] += 1
        return httpx.Response(429) if n["c"] < 3 else httpx.Response(200, json={"data": []})

    assert source(tmp_path, flaky).list_images(box(85, 25, 85.01, 25.01)).empty and n["c"] == 3
    always = source(tmp_path, lambda r: httpx.Response(503), retries=2)
    with pytest.raises(httpx.HTTPStatusError):
        always.list_images(box(85, 25, 85.01, 25.01))
    bad = source(tmp_path, lambda r: httpx.Response(401))
    with pytest.raises(httpx.HTTPStatusError):  # a bad token is not retried
        bad.list_images(box(85, 25, 85.01, 25.01))


def test_fetch_is_cached_resumable_and_hashed(tmp_path: Path) -> None:
    hits: list[str] = []
    body = b"\xff\xd8jpegbytes"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "graph.mapillary.com":
            return httpx.Response(200, json={"data": [rec(7)]})
        hits.append(str(req.url))
        assert "Authorization" not in req.headers  # the CDN link needs no token, so it is not sent
        return httpx.Response(200, content=body)

    src = source(tmp_path, handler)
    src.list_images(box(85.09, 25.59, 85.11, 25.61))
    p = src.fetch("7")
    assert p.read_bytes() == body and src.sha256("7") == hashlib.sha256(body).hexdigest()
    assert src.fetch("7") == p and len(hits) == 1  # second call reads the cache
    with pytest.raises(KeyError):
        src.fetch("999")


def test_fetch_many_survives_one_failure_and_never_logs_the_token(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "graph.mapillary.com":
            return httpx.Response(200, json={"data": [rec(1), rec(2)]})
        return (
            httpx.Response(404)
            if str(req.url).endswith("2.jpg")
            else httpx.Response(200, content=b"x")
        )

    src = source(tmp_path, handler)
    src.list_images(box(85.09, 25.59, 85.11, 25.61))
    with caplog.at_level("DEBUG"):
        got = src.fetch_many(["1", "2"])
    assert set(got) == {"1"} and "tok" not in caplog.text
