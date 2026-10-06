"""S01 ingest and QC (PLAN §8.2). Fixture mode copies the synthetic images; real mode lists the corridor's
Mapillary images, map-matches them, keeps one image per 5 m bin and direction and downloads it (``ingest.py``).

Downloads go to ``<data dir>/cache/raw/mapillary`` and are shared by every run. They are raw (Mapillary's own
blur only) and are never served: S02 writes the blurred copies that the API uses.
"""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import ClassVar

import geopandas as gpd
import pandas as pd
from shapely.ops import transform

from raasta.core import geo
from raasta.core.artefacts import read_artefact
from raasta.core.stage import RunContext, Stage, StageError
from raasta.ingest import build_tables, choose_frames, select_candidates
from raasta.stages._fixture_source import fixture_cache_key, fixture_dir, is_fixture
from raasta.stages.s04_projection import centreline_metric


class Ingest(Stage):
    id: ClassVar[str] = "S01"
    name: ClassVar[str] = "ingest"
    inputs: ClassVar[tuple[str, ...]] = ("centreline",)
    outputs: ClassVar[tuple[str, ...]] = ("images", "images_qc")
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline",)
    code_modules: ClassVar[tuple[str, ...]] = ("raasta.ingest",)

    def extra_cache_key(self, ctx: RunContext) -> str:
        if is_fixture(ctx):
            return fixture_cache_key(("images.parquet", "images_qc.parquet"))
        if ctx.corridor.imagery == "video_gpx":
            from raasta.video import video_dir

            listing = video_dir(ctx.run_dir.parent.parent, ctx.corridor.id) / "listing.parquet"
            return (
                hashlib.sha256(listing.read_bytes()).hexdigest() if listing.exists() else "missing"
            )
        return ""

    def run(self, ctx: RunContext) -> None:
        if is_fixture(ctx):
            for name in self.outputs:
                ctx.write(name, read_artefact(name, fixture_dir()))
            return
        if ctx.corridor.imagery == "video_gpx":
            self._video(ctx)
            return
        if ctx.corridor.imagery != "mapillary":
            raise StageError(self.id, f"imagery {ctx.corridor.imagery!r} is not supported yet")
        from raasta.sources.mapillary import MapillarySource, cached_listing

        centreline = ctx.read("centreline")
        assert isinstance(centreline, gpd.GeoDataFrame)
        line, crs = centreline_metric(centreline)
        area_xy = line.buffer(ctx.corridor.buffer_m)
        area = transform(lambda x, y, z=None: geo.xy_to_lonlat(crs, x, y), area_xy)
        data = ctx.run_dir.parent.parent
        try:
            source = MapillarySource(data / "cache" / "raw" / "mapillary")
        except RuntimeError as exc:
            raise StageError(self.id, str(exc)) from exc
        listing = cached_listing(
            source, area, date(ctx.cfg.pipeline.qc.min_capture_year, 1, 1), ctx.cfg.pipeline.scoring.tile_deg,
            data / "cache" / "mapillary_listing",
        )  # fmt: skip
        cands = select_candidates(listing, line, crs, ctx.cfg)
        urls = dict(zip(cands["image_id"], cands["thumb_url"], strict=True))
        chosen, kept = choose_frames(cands, lambda ids: source.fetch_many(ids, urls), ctx.cfg)
        images, qc = build_tables(chosen, kept, source.sha256, ctx.cfg)
        counts = pd.Series([r for r in qc["reason"] if r]).value_counts().to_dict()
        ctx.log.info(
            "%d images listed, %d placed on the road, %d kept; dropped: %s",
            len(listing),
            len(qc),
            int(qc["keep"].sum()),
            counts,
        )
        if not qc["keep"].any():
            raise StageError(self.id, "no usable image along the corridor")
        ctx.write("images", images)
        ctx.write("images_qc", qc)

    def _video(self, ctx: RunContext) -> None:
        """Frames cut from a dashcam video (``raasta video ingest``; ADR-018): already on disk, one every few
        metres. They go through the same map-matching, binning and pixel checks as Mapillary images."""
        from raasta.video import video_dir

        folder = video_dir(ctx.run_dir.parent.parent, ctx.corridor.id)
        if not (folder / "listing.parquet").exists():
            raise StageError(
                self.id, f"{folder}/listing.parquet is missing: run `raasta video ingest` first"
            )
        listing = pd.read_parquet(folder / "listing.parquet")
        centreline = ctx.read("centreline")
        assert isinstance(centreline, gpd.GeoDataFrame)
        line, crs = centreline_metric(centreline)
        cands = select_candidates(listing, line, crs, ctx.cfg)
        frames = folder / "frames"

        def local(ids: list[str]) -> dict[str, Path]:
            return {i: frames / f"{i}.jpg" for i in ids if (frames / f"{i}.jpg").exists()}

        def sha(image_id: str) -> str:
            return hashlib.sha256((frames / f"{image_id}.jpg").read_bytes()).hexdigest()

        chosen, kept = choose_frames(cands, local, ctx.cfg)
        images, qc = build_tables(chosen, kept, sha, ctx.cfg, source="video")
        counts = pd.Series([r for r in qc["reason"] if r]).value_counts().to_dict()
        ctx.log.info("%d video frames, %d placed on the road, %d kept; dropped: %s",
                     len(listing), len(qc), int(qc["keep"].sum()), counts)  # fmt: skip
        if not qc["keep"].any():
            raise StageError(self.id, "no usable video frame along the corridor")
        ctx.write("images", images)
        ctx.write("images_qc", qc)
