"""Shared helpers for stages that read OpenStreetMap data (real-imagery corridors; task B1)."""

from __future__ import annotations

from pathlib import Path

from raasta.core.stage import RunContext, StageError
from raasta.sources.osm import OsmCorridor, OsmError, build_query, load_corridor, query_key


def osm_cache_dir(ctx: RunContext) -> Path:
    """``<data dir>/cache/osm``: shared by all runs, so a corridor is pinned to one OSM snapshot."""
    return ctx.run_dir.parent.parent / "cache" / "osm"


def osm_cache_key(ctx: RunContext) -> str:
    """The query identifies the corridor definition; the cached response pins the data."""
    if ctx.corridor.osm is None:
        return ""
    try:
        return query_key(build_query(ctx.corridor.osm, ctx.cfg))
    except OsmError:
        return ""


def load_osm(ctx: RunContext) -> OsmCorridor:
    try:
        return load_corridor(ctx.corridor, ctx.cfg, osm_cache_dir(ctx))
    except OsmError as exc:
        raise StageError(ctx.stage.id, str(exc)) from exc
