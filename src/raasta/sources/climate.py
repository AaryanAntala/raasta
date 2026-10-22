"""Monthly rainfall climatology for a corridor (forecast input MMP; task B6).

ERA5 reanalysis hourly total precipitation, 1995-2024, at the ERA5 grid point nearest the corridor's midpoint, from
the Copernicus Climate Change Service (C3S) Climate Data Store, dataset ``reanalysis-era5-single-levels-timeseries``
(CC BY 4.0, commercial use allowed). Hours are moved to Indian time (UTC+5:30) and summed per calendar month, then
averaged over the years. HDM-4 uses MMP, the mean monthly precipitation (annual total / 12). IMD gridded rainfall is
the Indian reference and can replace this source.

The Climate Data Store needs an account that has accepted the dataset's licence; its API token is read from
``CDSAPI_KEY`` (and ``CDSAPI_URL``) in ``.env`` and is never logged. Answers are cached, so a run is reproducible
offline once fetched.
"""

from __future__ import annotations

import io
import json
import logging
import os
import tempfile
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)
DATASET = "reanalysis-era5-single-levels-timeseries"
DEFAULT_URL = "https://cds.climate.copernicus.eu/api"
YEARS = (1995, 2024)
IST = pd.Timedelta(hours=5, minutes=30)
SOURCE = (
    "ERA5 reanalysis hourly precipitation, Copernicus Climate Change Service (C3S) Climate Data Store, CC BY 4.0. "
    "Contains modified Copernicus Climate Change Service information 2026"
)

#: ``retrieve(request, target)``: fetch one Climate Data Store request into the file ``target``
Retrieve = Callable[[Mapping[str, Any], Path], None]


def cds_retrieve(request: Mapping[str, Any], target: Path) -> None:
    """Fetch one request of ``DATASET`` with the official client; needs ``CDSAPI_KEY`` in the environment."""
    key = os.environ.get("CDSAPI_KEY", "")
    if not key:
        raise RuntimeError("CDSAPI_KEY is not set (Climate Data Store API token, see .env.example)")
    import cdsapi

    client = cdsapi.Client(
        url=os.environ.get("CDSAPI_URL") or DEFAULT_URL, key=key, quiet=True, progress=False
    )
    client.retrieve(DATASET, dict(request), str(target))


def read_hourly(payload: bytes) -> pd.DataFrame:
    """``valid_time`` (UTC) and ``tp`` (metres in the hour) from the zipped CSV the time-series dataset returns."""
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in the ERA5 answer, got {z.namelist()}")
        df = pd.read_csv(z.open(names[0]), parse_dates=["valid_time"])
    if not {"valid_time", "tp"} <= set(df.columns):
        raise ValueError(f"ERA5 CSV lacks valid_time or tp: {list(df.columns)}")
    return df


def climatology(hourly: pd.DataFrame) -> list[float]:
    """Mean rainfall (mm) of each calendar month in Indian time over ``YEARS``, from hourly ERA5 ``tp``."""
    local = hourly["valid_time"] + IST
    in_years = local.dt.year.between(*YEARS)
    mm = hourly.loc[in_years, "tp"].astype(float) * 1000.0
    months = local[in_years].dt.month
    years = local[in_years].dt.year.nunique()
    want = YEARS[1] - YEARS[0] + 1
    if years != want or hourly["tp"].isna().any():
        raise ValueError(f"ERA5 answer covers {years} of {want} years or has gaps")
    total = mm.groupby(months).sum()
    return [round(float(total.get(m, 0.0)) / years, 1) for m in range(1, 13)]


def monthly_rainfall(
    lon: float, lat: float, cache_dir: Path, retrieve: Retrieve | None = None
) -> dict[str, Any]:
    """``{"months_mm": [12 values], "annual_mm", "mmp_mm", "source", "years", ...}`` for the point (cached)."""
    key = f"{lat:.2f}_{lon:.2f}"
    path = cache_dir / f"era5_cds_{key}.json"
    if path.exists():
        return json.loads(path.read_text())  # type: ignore[no-any-return]
    request = {
        "variable": ["total_precipitation"],
        "location": {"longitude": round(lon, 2), "latitude": round(lat, 2)},
        "date": [f"{YEARS[0]}-01-01/{YEARS[1]}-12-31"],
        "data_format": "csv",
    }
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "era5.zip"
        (retrieve or cds_retrieve)(request, target)
        hourly = read_hourly(target.read_bytes())
    months = climatology(hourly)
    annual = sum(months)
    out = {"months_mm": months, "annual_mm": round(annual, 1), "mmp_mm": round(annual / 12, 1),
           "years": f"{YEARS[0]}-{YEARS[1]}", "lonlat": [round(lon, 2), round(lat, 2)],
           "grid_lonlat": [float(hourly["longitude"].iloc[0]), float(hourly["latitude"].iloc[0])],
           "source": SOURCE}  # fmt: skip
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def corridor_mmp(centreline: Any, data_dir: Path, fallback: float) -> tuple[float, str]:
    """``(MMP mm/month, source)`` at the centreline's midpoint; the configured fallback if the service fails."""
    try:
        geom = centreline["geometry"].iloc[0]
        mid = geom.interpolate(0.5, normalized=True)
        rain = monthly_rainfall(mid.x, mid.y, data_dir / "cache" / "climate")
        return float(rain["mmp_mm"]), f"{rain['source']}, {rain['years']}"
    except Exception as exc:  # the forecast still runs; the source says what was used
        log.warning("rainfall unavailable (%s); using the configured fallback", exc)
        return fallback, "configured fallback"
