"""Reading and writing validated artefacts (PLAN §5.2.2, §6).

Every write validates against the contract first; every read validates again, so a stage can trust
what it loads. Geo artefacts are GeoParquet, the rest plain Parquet.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from raasta.core.contracts import (
    arrow_schema,
    get_contract,
    validate_frame,
)


def artefact_path(name: str, directory: Path) -> Path:
    return directory / get_contract(name).filename


def write_artefact(name: str, df: pd.DataFrame, directory: Path) -> Path:
    """Validate ``df`` against the contract ``name`` and write it under ``directory``."""
    contract = get_contract(name)
    valid = validate_frame(name, df)
    directory.mkdir(parents=True, exist_ok=True)
    path = artefact_path(name, directory)
    if contract.is_geo:
        assert isinstance(valid, gpd.GeoDataFrame)
        valid.to_parquet(path, index=False)
    else:
        table = pa.Table.from_pandas(valid, schema=arrow_schema(name), preserve_index=False)
        pq.write_table(table, path)
    return path


def read_artefact(name: str, directory: Path) -> pd.DataFrame:
    """Read and re-validate an artefact."""
    contract = get_contract(name)
    path = artefact_path(name, directory)
    if not path.exists():
        raise FileNotFoundError(f"artefact {name!r} not found at {path}")
    raw = gpd.read_parquet(path) if contract.is_geo else pd.read_parquet(path)
    return validate_frame(name, raw)
