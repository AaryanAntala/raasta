"""Mapillary imagery source (PLAN §4.2; task B2).

``list_images`` asks the Graph API for images inside a lon/lat area. The API rejects bboxes of
0.01 deg² or more and returns at most ``limit`` images per request, so the area is cut into tiles
below that size and any tile that returns a full page is split in four and asked again (this avoids
relying on paging behaviour). ``fetch`` downloads one image into a resumable cache keyed by image id.
The token is read from ``MAPILLARY_TOKEN`` and is never logged.

Images are CC BY-SA 4.0: the attribution "© Mapillary contributors, CC BY-SA" must be shown with
any use of them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

log = logging.getLogger(__name__)

API = "https://graph.mapillary.com/images"
FIELDS = (
    "id,geometry,computed_geometry,captured_at,compass_angle,computed_compass_angle,camera_type,"
    "camera_parameters,sequence,width,height,make,model,quality_score,thumb_2048_url"
)
MAX_BBOX_DEG2 = 0.01
TILE_SIDE_DEG = 0.09  # 0.09 ** 2 = 0.0081, under the limit
PAGE_LIMIT = 2000
MAX_WORKERS = 8
RETRY_STATUS = {429, 500, 502, 503, 504}
ATTRIBUTION = "© Mapillary contributors, CC BY-SA"
COLUMNS = [
    "image_id", "lon", "lat", "position_is_computed", "heading_deg", "captured_at", "camera_type",
    "camera_parameters", "sequence_id", "width", "height", "make", "model", "quality_score", "thumb_url",
]  # fmt: skip

BBox = tuple[float, float, float, float]  # (west, south, east, north)


class ImageSource(ABC):
    """Anything that can list and download street-level images for an area."""

    @abstractmethod
    def list_images(
        self, area: BaseGeometry, since: date | None = None, limit: int = ..., tile_deg: float = ...
    ) -> pd.DataFrame: ...

    @abstractmethod
    def fetch(self, image_id: str) -> Path: ...


def area_deg2(b: BBox) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def tile_geometry(area: BaseGeometry, side_deg: float = TILE_SIDE_DEG) -> list[BBox]:
    """Grid cells (each under ``MAX_BBOX_DEG2``) that intersect ``area`` and together cover it."""
    w, s, e, n = area.bounds
    cols, rows = max(1, math.ceil((e - w) / side_deg)), max(1, math.ceil((n - s) / side_deg))
    dx, dy = (e - w) / cols, (n - s) / rows
    out = []
    for i in range(cols):
        for j in range(rows):
            cell = (w + i * dx, s + j * dy, w + (i + 1) * dx, s + (j + 1) * dy)
            if area.intersects(box(*cell)):
                out.append(cell)
    return out


def split4(b: BBox) -> list[BBox]:
    w, s, e, n = b
    mx, my = (w + e) / 2, (s + n) / 2
    return [(w, s, mx, my), (mx, s, e, my), (w, my, mx, n), (mx, my, e, n)]


def parse_image(d: dict[str, Any]) -> dict[str, Any]:
    """One API record as a row; the computed position and heading are preferred when present."""
    computed = d.get("computed_geometry") or None
    geom = computed or d.get("geometry") or {}
    lon, lat = geom.get("coordinates", (None, None))
    heading = d.get("computed_compass_angle")
    if heading is None:
        heading = d.get("compass_angle")
    captured = d.get("captured_at")
    return {
        "image_id": str(d["id"]),
        "lon": lon,
        "lat": lat,
        "position_is_computed": computed is not None,
        "heading_deg": heading,
        "captured_at": None if captured is None else datetime.fromtimestamp(captured / 1000, UTC),
        "camera_type": d.get("camera_type"),
        "camera_parameters": d.get("camera_parameters"),
        "sequence_id": d.get("sequence"),
        "width": d.get("width"),
        "height": d.get("height"),
        "make": d.get("make"),
        "model": d.get("model"),
        "quality_score": d.get("quality_score"),
        "thumb_url": d.get("thumb_2048_url"),
    }


class MapillarySource(ImageSource):
    def __init__(
        self,
        cache_dir: Path,
        token: str | None = None,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        retries: int = 4,
    ) -> None:
        self._token = token or os.environ.get("MAPILLARY_TOKEN", "")
        if not self._token:
            raise RuntimeError("MAPILLARY_TOKEN is not set (put it in .env, never in chat or git)")
        self.cache_dir = cache_dir
        self.client = client or httpx.Client(timeout=60.0, follow_redirects=True)
        self._sleep, self._retries = sleep, retries
        self._urls: dict[str, str] = {}
        cache_dir.mkdir(parents=True, exist_ok=True)

    # -- HTTP with polite retries (no token in log lines) ------------------------------------
    def _get(
        self, url: str, params: dict[str, Any] | None = None, auth: bool = True
    ) -> httpx.Response:
        headers = {"Authorization": f"OAuth {self._token}"} if auth else {}
        for attempt in range(self._retries + 1):
            try:
                r = self.client.get(url, params=params, headers=headers)
            except httpx.TransportError as exc:
                if attempt == self._retries:
                    raise
                log.warning("Mapillary request failed (%s); retrying", type(exc).__name__)
            else:
                if r.status_code not in RETRY_STATUS or attempt == self._retries:
                    r.raise_for_status()
                    return r
                log.warning("Mapillary returned %d; retrying", r.status_code)
            self._sleep(min(30.0, 1.5 * 2**attempt))
        raise AssertionError("unreachable")

    def _query(
        self, b: BBox, since: date | None, limit: int, depth: int = 0
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "bbox": ",".join(f"{v:.6f}" for v in b), "fields": FIELDS, "limit": limit, "is_pano": "false",
        }  # fmt: skip
        if since:
            params["start_captured_at"] = datetime(
                since.year, since.month, since.day, tzinfo=UTC
            ).isoformat()
        data: list[dict[str, Any]] = self._get(API, params).json().get("data", [])
        if (
            len(data) >= limit and depth < 8
        ):  # a full page may be truncated: ask again on smaller tiles
            return [x for q in split4(b) for x in self._query(q, since, limit, depth + 1)]
        return data

    def list_images(
        self,
        area: BaseGeometry,
        since: date | None = None,
        limit: int = PAGE_LIMIT,
        tile_deg: float = TILE_SIDE_DEG,
    ) -> pd.DataFrame:
        rows: dict[str, dict[str, Any]] = {}
        for tile in tile_geometry(area, tile_deg):
            for d in self._query(tile, since, limit):
                rows[str(d["id"])] = parse_image(d)  # tiles can return the same image twice
        df = pd.DataFrame(list(rows.values()), columns=COLUMNS)
        self._urls.update(dict(zip(df["image_id"], df["thumb_url"], strict=True)))
        return df.sort_values(["sequence_id", "captured_at", "image_id"]).reset_index(drop=True)

    # -- download -----------------------------------------------------------------------------
    def path_for(self, image_id: str) -> Path:
        return self.cache_dir / f"{image_id}.jpg"

    def fetch(self, image_id: str, url: str | None = None) -> Path:
        """Download one image (a no-op when cached) and record its sha256 next to it."""
        path = self.path_for(image_id)
        if path.exists() and path.with_suffix(".sha256").exists():
            return path
        url = url or self._urls.get(image_id)
        if not url:
            raise KeyError(f"no download URL known for image {image_id}; call list_images first")
        body = self._get(url, auth=False).content
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(path)
        path.with_suffix(".sha256").write_text(hashlib.sha256(body).hexdigest())
        return path

    def fetch_many(
        self, image_ids: Iterable[str], urls: dict[str, str] | None = None
    ) -> dict[str, Path]:
        """Download in parallel (at most ``MAX_WORKERS``); one failed image does not stop the rest.

        ``urls`` gives download links for images not listed in this session (a cached listing).
        """
        ids = list(image_ids)
        out: dict[str, Path] = {}
        links = urls or {}
        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            for i, fut in [(i, pool.submit(self.fetch, i, links.get(i))) for i in ids]:
                try:
                    out[i] = fut.result()
                except Exception as exc:
                    log.warning("image %s not downloaded: %s", i, type(exc).__name__)
        return out

    def sha256(self, image_id: str) -> str:
        return self.path_for(image_id).with_suffix(".sha256").read_text().strip()


def cached_listing(
    source: ImageSource, area: Any, since: date, tile_deg: float, cache_dir: Path
) -> pd.DataFrame:
    """Image listing for ``area``, kept on disk so a re-run does not ask Mapillary again."""
    key = hashlib.sha256(f"{area.wkt}|{since}|{tile_deg}".encode()).hexdigest()[:16]
    path = cache_dir / f"listing_{key}.parquet"
    if path.exists():
        cached = pd.read_parquet(path)
        return cached.assign(camera_parameters=cached["camera_parameters"].map(json.loads))
    df = source.list_images(area, since=since, tile_deg=tile_deg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.assign(camera_parameters=df["camera_parameters"].map(json.dumps)).to_parquet(path)
    return df
