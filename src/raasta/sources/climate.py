"""Monthly rainfall climatology for a corridor (forecast input MMP; task B6).

ERA5 reanalysis daily precipitation through the Open-Meteo archive API (free, no key), 1995-2024, at the corridor's
midpoint, averaged per calendar month. HDM-4 uses MMP, the mean monthly precipitation (annual total / 12). IMD
gridded rainfall is the Indian reference and can replace this source; ERA5 is used because it is reachable without
registration. Answers are cached, so a run is reproducible offline once fetched.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)
URL = "https://archive-api.open-meteo.com/v1/archive"
YEARS = (1995, 2024)


def monthly_rainfall(
    lon: float, lat: float, cache_dir: Path, client: httpx.Client | None = None
) -> dict[str, Any]:
    """``{"months_mm": [12 values], "annual_mm", "mmp_mm", "source", "years"}`` for the point (cached)."""
    key = f"{lat:.2f}_{lon:.2f}"
    path = cache_dir / f"rain_{key}.json"
    if path.exists():
        return json.loads(path.read_text())  # type: ignore[no-any-return]
    client = client or httpx.Client(timeout=180)
    r = client.get(URL, params={
        "latitude": round(lat, 2), "longitude": round(lon, 2), "start_date": f"{YEARS[0]}-01-01",
        "end_date": f"{YEARS[1]}-12-31", "daily": "precipitation_sum", "timezone": "Asia/Kolkata",
    })  # fmt: skip
    r.raise_for_status()
    daily = r.json()["daily"]
    total: dict[int, float] = defaultdict(float)
    years = set()
    for day, mm in zip(daily["time"], daily["precipitation_sum"], strict=True):
        if mm is not None:
            total[int(day[5:7])] += float(mm)
            years.add(day[:4])
    if len(years) < 20:
        raise ValueError(f"only {len(years)} years of rainfall returned")
    months = [round(total[m] / len(years), 1) for m in range(1, 13)]
    annual = sum(months)
    out = {"months_mm": months, "annual_mm": round(annual, 1), "mmp_mm": round(annual / 12, 1),
           "years": f"{YEARS[0]}-{YEARS[1]}", "lonlat": [round(lon, 2), round(lat, 2)],
           "source": "ERA5 reanalysis daily precipitation via the Open-Meteo archive API"}  # fmt: skip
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
