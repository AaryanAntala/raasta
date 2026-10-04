"""S06 centreline and chainage reference (PLAN §8.1, §8.4; task D1).

Fixture mode reads the synthetic centreline; real mode builds it from OpenStreetMap (``sources/osm.py``).
In both cases the length is recomputed in the corridor's metric CRS (never trusted from input) and
the direction of the corridor config is applied.
"""

from __future__ import annotations

from typing import ClassVar

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from raasta.core import geo
from raasta.core.artefacts import read_artefact
from raasta.core.config import Corridor
from raasta.core.contracts import CRS_WGS84
from raasta.core.stage import RunContext, Stage, StageError
from raasta.stages._fixture_source import fixture_cache_key, fixture_dir, is_fixture
from raasta.stages._osm_source import load_osm, osm_cache_key


def finalise_centreline(gdf: gpd.GeoDataFrame, corridor: Corridor) -> gpd.GeoDataFrame:
    """Validate a single-row centreline, apply the survey direction and recompute its length."""
    if len(gdf) != 1:
        raise ValueError(f"centreline must have exactly one row, got {len(gdf)}")
    row = gdf.iloc[0]
    coords = np.asarray(row.geometry.coords, dtype=float)
    if len(coords) < 2:
        raise ValueError("centreline needs at least two vertices")
    if corridor.direction == "reverse":
        coords = coords[::-1]
    crs = geo.metric_crs(float(coords[0, 0]), float(coords[0, 1]))
    x, y = geo.lonlat_to_xy(crs, coords[:, 0], coords[:, 1])
    length = float(LineString(np.column_stack([x, y])).length)
    out = gdf.copy()
    out.at[out.index[0], "corridor_id"] = corridor.id
    out.at[out.index[0], "length_m"] = length
    out = out.set_geometry(gpd.GeoSeries([LineString(coords)], index=out.index, crs=CRS_WGS84))
    return out


class Centreline(Stage):
    id: ClassVar[str] = "S06"
    name: ClassVar[str] = "centreline"
    outputs: ClassVar[tuple[str, ...]] = ("centreline",)
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline",)

    def extra_cache_key(self, ctx: RunContext) -> str:
        if is_fixture(ctx):
            return fixture_cache_key(("centreline.geoparquet",))
        return osm_cache_key(ctx)

    def run(self, ctx: RunContext) -> None:
        if is_fixture(ctx):
            gdf = read_artefact("centreline", fixture_dir())
        else:
            gdf = load_osm(ctx).centreline
        assert isinstance(gdf, gpd.GeoDataFrame)
        try:
            ctx.write("centreline", finalise_centreline(gdf, ctx.corridor))
        except ValueError as exc:
            raise StageError(self.id, str(exc)) from exc
