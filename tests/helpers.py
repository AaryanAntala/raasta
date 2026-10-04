"""Shared test helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import geopandas as gpd
import pandas as pd
import pyarrow as pa
from shapely.geometry import LineString, Point, Polygon

from raasta.core.contracts import CRS_WGS84, columns, get_contract

NOW = datetime(2026, 10, 2, 12, 0, tzinfo=UTC)


def _value(col: Any, i: int) -> Any:
    if col.literal:
        return col.literal[i % len(col.literal)]
    if col.is_json:
        return "{}"
    t = col.arrow_type
    if pa.types.is_timestamp(t):
        return NOW
    if pa.types.is_boolean(t):
        return True
    if pa.types.is_integer(t):
        return i + 1
    if pa.types.is_floating(t):
        return float(i) + 0.5
    if pa.types.is_list(t):
        inner = t.value_type
        return [i + 1] if pa.types.is_integer(inner) else [f"v{i}"]
    return f"{col.name}_{i}"


def sample_frame(name: str, n: int = 2) -> pd.DataFrame:
    contract = get_contract(name)
    rows = []
    for i in range(n):
        row = {c.name: _value(c, i) for c in columns(name)}
        # keys must differ across rows
        for k in contract.key:
            c = next(c for c in columns(name) if c.name == k)
            if c.literal:
                continue
            row[k] = _value(c, i + 10 * i)
        rows.append(row)
    df = pd.DataFrame(rows)
    # Literal keys (e.g. segment_drainage.side, forecast.horizon_label) differ via the cycle.
    if not contract.is_geo:
        return df
    geoms = {
        "Point": lambda i: Point(77.0 + 0.001 * i, 28.0),
        "LineString": lambda i: LineString([(77.0 + 0.001 * i, 28.0), (77.001 + 0.001 * i, 28.0)]),
        "Polygon": lambda i: Polygon([(0, 0), (1, 0), (1, 1), (0, 0)]),
    }
    kind = contract.geometry[0]  # type: ignore[index]
    return gpd.GeoDataFrame(df, geometry=[geoms[kind](i) for i in range(n)], crs=CRS_WGS84)
