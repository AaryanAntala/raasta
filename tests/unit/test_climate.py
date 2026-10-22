from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from raasta.sources.climate import YEARS, climatology, monthly_rainfall


def era5_zip(hours: pd.DatetimeIndex, tp_m: float) -> bytes:
    """A zipped CSV shaped like the Climate Data Store's time-series answer."""
    df = pd.DataFrame({"valid_time": hours, "tp": tp_m, "latitude": 28.5, "longitude": 77.0})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("reanalysis-era5-single-levels-timeseries-sfc.csv", df.to_csv(index=False))
    return buf.getvalue()


def all_hours() -> pd.DatetimeIndex:
    return pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[1]}-12-31 23:00", freq="h")


def test_monthly_rainfall_sums_hours_per_month_and_caches(tmp_path: Path) -> None:
    calls: list[Mapping[str, Any]] = []

    def fake(request: Mapping[str, Any], target: Path) -> None:
        calls.append(request)
        target.write_bytes(era5_zip(all_hours(), 0.0001))  # 0.1 mm every hour

    out = monthly_rainfall(77.05, 28.45, tmp_path, retrieve=fake)
    # January in Indian time: 31 days x 24 h x 0.1 mm, less the 5.5 h of 1 January 1995 before the series starts
    # and plus none after it; averaged over 30 years
    jan = (31 * 24 * 30 - 5.5) * 0.1 / 30
    assert out["months_mm"][0] == pytest.approx(jan, abs=0.05)
    assert out["months_mm"][1] == pytest.approx(28.25 * 24 * 0.1, abs=0.5)  # leap years included
    assert out["grid_lonlat"] == [77.0, 28.5] and "Copernicus" in out["source"]
    assert calls[0]["variable"] == ["total_precipitation"] and calls[0]["data_format"] == "csv"
    assert monthly_rainfall(77.05, 28.45, tmp_path, retrieve=fake) == out  # cached
    assert len(calls) == 1


def test_short_or_gappy_answers_are_refused() -> None:
    short = pd.DataFrame({"valid_time": all_hours()[: 24 * 365 * 5], "tp": 0.0})
    with pytest.raises(ValueError, match="years"):
        climatology(short)
    gappy = pd.DataFrame({"valid_time": all_hours(), "tp": 0.0})
    gappy.loc[10, "tp"] = float("nan")
    with pytest.raises(ValueError, match="gaps"):
        climatology(gappy)


def test_missing_token_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CDSAPI_KEY", raising=False)
    with pytest.raises(RuntimeError, match="CDSAPI_KEY"):
        monthly_rainfall(77.0, 28.5, tmp_path)
