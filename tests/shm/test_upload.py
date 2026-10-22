"""Bridge monitoring on an uploaded table: any sensors, as shares of the load or in the monitor's own features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from raasta.shm.upload import TableError, analyse, prepare


def table(
    drop: float = 1.0, seed: int = 1, n: int = 90, at: int = 60, healthy_col: bool = False
) -> bytes:
    """Six sensors sharing a load that varies threefold; from row ``at`` sensor S4 carries ``drop`` of its share."""
    rng = np.random.default_rng(seed)
    load = rng.uniform(50, 150, n)
    x = load[:, None] * np.linspace(0.7, 1.2, 6)[None, :] * (1 + rng.normal(0, 0.02, (n, 6)))
    x[at:, 3] *= drop
    df = pd.DataFrame(x, columns=[f"S{i + 1}" for i in range(6)])
    df.insert(0, "time", pd.date_range("2026-01-01", periods=n, freq="D").astype(str))
    if healthy_col:
        df["healthy"] = (np.arange(n) < 40).astype(int)
    return df.to_csv(index=False).encode()


def test_a_member_losing_part_of_its_share_is_found_and_named() -> None:
    r = analyse(table(0.85), healthy_events=40)
    assert r["readings_as_shares"]
    (first, *_) = r["alarms"]
    assert first["sensors"] == ["S4"] and first["time"] >= "2026-03-02"
    assert "S4 carries" in first["explanation"] and "less of the load" in first["explanation"]
    assert not any(e["alarm"] for e in r["events"][:60])


def test_a_heavier_load_alone_does_not_alarm() -> None:
    r = analyse(table(1.0), healthy_events=40)
    assert r["alarms"] == []


def test_healthy_column_marks_the_healthy_period() -> None:
    r = analyse(table(0.85, healthy_col=True))
    assert r["healthy_events"] == 40 and r["healthy_from"] == "the healthy column"
    assert r["alarms"] and r["alarms"][0]["sensors"] == ["S4"]


def test_default_healthy_period_is_the_first_third() -> None:
    _, healthy, _ = prepare(pd.read_csv(pd.io.common.BytesIO(table())))
    assert int(healthy.sum()) == 30


def test_columns_in_the_monitors_own_names_are_used_as_they_are() -> None:
    df = pd.read_csv(pd.io.common.BytesIO(table()))
    df = df.rename(columns={f"S{i}": f"strain|S{i}|raise|{30 + i}" for i in range(1, 7)})
    t, _, _ = prepare(df)
    assert [c for c in t.columns if c.startswith("strain|")] == list(df.columns[1:7])
    assert not t.attrs["shares_only"]


def test_temperature_is_a_covariate_not_a_sensor() -> None:
    df = pd.read_csv(pd.io.common.BytesIO(table()))
    df["temperature"] = np.linspace(5, 30, len(df))
    t, _, cov = prepare(df)
    assert cov == ["temperature"] and "shape|temperature" not in t.columns


@pytest.mark.parametrize(
    ("csv", "healthy", "message"),
    [
        (b"not,a\n", None, "no rows"),
        (b"time,S1\n2026-01-01,1\n2026-01-02,2\n2026-01-03,3\n", None, "two numeric sensor"),
        (table(), 3, "at least 5"),
        (table(), 90, "nothing left to monitor"),
    ],
)
def test_unusable_tables_say_why(csv: bytes, healthy: int | None, message: str) -> None:
    with pytest.raises(TableError, match=message):
        analyse(csv, healthy_events=healthy)
