"""Bridge monitoring on an uploaded table of sensor readings (any bridge, any sensors).

The table is a CSV with one row per event (a vehicle pass, an opening, a daily or hourly reading) and:
- ``time`` (optional): when the event happened, ISO 8601 or a date. Rows are taken in that order.
- ``healthy`` (optional): 1 for events known to be from the healthy bridge, 0 otherwise. Without it, the first
  ``healthy_events`` rows are the healthy period (by default the first third, at least 5).
- ``temperature`` (optional): air or steel temperature. Its effect is learnt on the healthy events and removed.
- every other numeric column: one sensor's reading at that event (peak strain, mean strain under a test load, an
  acceleration amplitude, a frequency...). The name is the sensor's name.

Columns already in the monitor's feature names (``strain|SG1|raise|60``, ``shape|A05y``, ``freq|mode1``,
``trans|A05y~A11y|30-50``: what ``raasta.shm.features`` makes from raw recordings) are used as they are. A plain
column is taken as a share: the reading divided by the mean of the plain readings at that event, so the load (a
heavier truck, more traffic) cancels, and one member carrying a different share of it stands out. Plain columns
should therefore be the same kind of reading (all strains, or all accelerations); other kinds go in with the names
above.
"""

from __future__ import annotations

import dataclasses
import io
import re
from typing import Any

import numpy as np
import pandas as pd

from raasta.shm.config import ShmConfig
from raasta.shm.monitor import ID_COLUMNS, assess

KINDS = ("strain", "shape", "freq", "trans")
MAX_ROWS = 20_000
MAX_SENSORS = (
    2000  # reading columns (Vänersborg has 448: 16 gauges x 2 directions x 14 angle bands)
)


class TableError(ValueError):
    """The uploaded table cannot be used; the message says why, in words for the person who uploaded it."""


def read_table(data: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception as e:
        raise TableError(f"the file is not a readable CSV ({e})") from e
    if df.empty:
        raise TableError("the table has no rows")
    if len(df) > MAX_ROWS:
        raise TableError(f"the table has {len(df)} rows; at most {MAX_ROWS} are accepted")
    return df


def prepare(
    df: pd.DataFrame,
    healthy_events: int | None = None,
    healthy_rows: tuple[int, int] | None = None,
    healthy_dates: tuple[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """The monitor's table, the healthy events and the covariates, from an uploaded table.

    The healthy period, first match wins: ``healthy_rows`` (first and last row, counted from 0 in time order, as
    picked on the page's chart), ``healthy_dates`` (from, to; either may be empty), the table's ``healthy`` column,
    the first ``healthy_events`` rows, the first third."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    if "time" in lower:
        t = pd.to_datetime(df[lower["time"]], errors="coerce", utc=True)
        if t.isna().all():
            raise TableError("the time column could not be read as dates or times")
        df = df.assign(_t=t).sort_values("_t", kind="stable").reset_index(drop=True)
        out = pd.DataFrame(index=df.index)
        out["time"] = df["_t"]
    else:
        out["time"] = pd.Timestamp("2000-01-01", tz="UTC") + pd.to_timedelta(
            np.arange(len(df)), unit="h"
        )
    out["record_id"] = (
        [f"row {i + 2}" for i in range(len(df))]
        if "record_id" not in lower
        else df[lower["record_id"]].astype(str)
    )
    out["event"] = (
        0
        if "event" not in lower
        else pd.to_numeric(df[lower["event"]], errors="coerce").fillna(0).astype(int)
    )
    covariates = []
    if "temperature" in lower:
        out["temperature"] = pd.to_numeric(df[lower["temperature"]], errors="coerce")
        covariates.append("temperature")
    skip = {"time", "healthy", "temperature", "record_id", "event", "_t", "state"} | set(ID_COLUMNS)
    cols: dict[str, pd.Series] = {}
    for c in df.columns:
        if c.lower() in skip:
            continue
        values = pd.to_numeric(df[c], errors="coerce")
        if values.notna().sum() < 3:
            continue  # a text or empty column
        cols[c if c.split("|", 1)[0] in KINDS else f"shape|{c}"] = values
    plain = [c for c in cols if c.startswith("shape|") and c[6:] in df.columns]
    sensors = len(cols)
    if sensors < 2:
        raise TableError("at least two numeric sensor columns are needed")
    if sensors > MAX_SENSORS:
        raise TableError(f"{sensors} reading columns; at most {MAX_SENSORS} are accepted")
    healthy, how = _healthy(df, out, lower, healthy_events, healthy_rows, healthy_dates)
    faults = pd.Series("", index=df.index)
    if len(plain) >= 2:
        # plain readings become each sensor's share of the event's total, so the load (a heavier truck, more
        # traffic) cancels and a member carrying a different share stands out. A faulty reading is left out and
        # reported apart (a dead gauge is a maintenance job, not damage); the event's load is then taken from the
        # sensors left, weighted by their healthy shares, so the others' shares do not move.
        block = pd.DataFrame({c: cols[c] for c in plain})
        bad = _faulty(block, healthy)
        for c in plain:
            sep = faults.where(faults == "", faults + "; ")
            faults = faults.where(~bad[c], sep + f"{c[6:]}: {bad.attrs[c]}")
        block = block.mask(bad)
        typical = (block[healthy].abs().div(block[healthy].abs().mean(axis=1), axis=0)).median()
        typical = (typical / typical.mean()).fillna(1.0)
        present = block.notna()
        total = block.abs().sum(axis=1) / present.mul(typical, axis=1).sum(axis=1)
        total = total.replace(0.0, np.nan)
        for c in plain:
            cols[c] = block[c] / total
    shares_only = len(plain) >= 2 and len(plain) == len(cols)
    out = pd.concat([out, pd.DataFrame(cols, index=df.index)], axis=1)
    if faults.ne("").any():
        out["faults"] = faults
    out["state"] = np.where(healthy, "healthy (learning)", "monitored")
    out.attrs["healthy_from"] = how
    out.attrs["shares_only"] = shares_only
    return out, healthy, covariates


def _faulty(block: pd.DataFrame, healthy: pd.Series) -> pd.DataFrame:
    """Readings that cannot be trusted, per event and sensor: missing, about zero for a sensor that normally reads
    well away from it (dead), or the same value 3 or more events in a row (stuck). ``attrs[sensor]`` says why."""
    bad = pd.DataFrame(False, index=block.index, columns=block.columns)
    for c in block.columns:
        v = block[c]
        typical = v[healthy].abs().median()
        missing = v.isna() & bool(v.notna().any())
        dead = v.notna() & (v.abs() <= 0.02 * typical) & (typical > 0)
        run = v.ne(v.shift()).cumsum()
        stuck = v.notna() & ~dead & (v.groupby(run).transform("size") >= 3)
        bad[c] = missing | dead | stuck
        reason = "stuck: the same reading event after event" if stuck.any() else ""
        reason = "reads zero: no output" if dead.any() else reason
        bad.attrs[c] = reason or "reading missing"
    return bad


def _healthy(
    df: pd.DataFrame,
    out: pd.DataFrame,
    lower: dict[str, str],
    healthy_events: int | None,
    healthy_rows: tuple[int, int] | None,
    healthy_dates: tuple[str, str] | None,
) -> tuple[pd.Series, str]:
    """The healthy events and how they were chosen (see ``prepare``)."""
    if healthy_rows is not None:
        lo, hi = sorted(healthy_rows)
        healthy = pd.Series((np.arange(len(df)) >= lo) & (np.arange(len(df)) <= hi), index=df.index)
        how = f"rows {lo + 1} to {hi + 1} in time order"
    elif healthy_dates is not None:
        t = out["time"]
        start = (
            pd.to_datetime(healthy_dates[0], utc=True, errors="coerce")
            if healthy_dates[0]
            else t.min()
        )
        end = (
            pd.to_datetime(healthy_dates[1], utc=True, errors="coerce")
            if healthy_dates[1]
            else t.max()
        )
        if pd.isna(start) or pd.isna(end):
            raise TableError("the healthy period's dates could not be read")
        healthy = (t >= start) & (t <= end + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1))
        how = f"{healthy_dates[0] or 'the start'} to {healthy_dates[1] or 'the end'}"
    elif "healthy" in lower:
        flag = df[lower["healthy"]].astype(str).str.strip().str.lower()
        healthy = flag.isin(["1", "true", "yes", "y", "healthy"])
        how = "the healthy column"
    else:
        n = healthy_events or max(5, len(df) // 3)
        healthy = pd.Series(np.arange(len(df)) < n, index=df.index)
        how = f"the first {n} rows"
    return healthy, how


def analyse(
    data: bytes,
    healthy_events: int | None = None,
    healthy_rows: tuple[int, int] | None = None,
    healthy_dates: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Score every event of an uploaded table and return what the page shows, with each sensor's score at each
    event (for the page's per-sensor chart and heat map)."""
    table, healthy, covariates = prepare(
        read_table(data), healthy_events, healthy_rows, healthy_dates
    )
    cfg = ShmConfig()
    shares_only = bool(table.attrs.get("shares_only"))
    if shares_only:
        # shares already remove the common load; learning further "healthy patterns" from a handful of sensors
        # would absorb the very change sought (simulated: a member losing 15 % of its share was found in 2 of 10
        # tables with them, 10 of 10 without, with no false alarm either way)
        cfg = dataclasses.replace(cfg, max_common_modes=0)
    if healthy.sum() < cfg.min_baseline_events:
        raise TableError(
            f"the healthy period needs at least {cfg.min_baseline_events} events; it has {int(healthy.sum())}"
        )
    if healthy.all():
        raise TableError("every event is marked healthy: there is nothing left to monitor")
    try:
        res = assess(table, healthy, cfg, covariates=covariates)
    except ValueError as e:
        raise TableError(str(e)) from e
    ev = res.events
    keep = [
        c
        for c in (
            "record_id",
            "time",
            "state",
            "baseline",
            "score",
            "unusual",
            "alarm",
            "top_sensors",
            "explanation",
        )
        if c in ev
    ]
    events = ev[keep].copy()
    events["time"] = events["time"].astype(str)
    events = events.replace({np.nan: None})

    def plain(v: Any) -> Any:
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [plain(x) for x in v]
        if isinstance(v, pd.Timestamp):
            return v.isoformat()
        if hasattr(v, "item"):
            return v.item()
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v

    det = res.detectability or {}
    result: dict[str, Any] = plain({
        "rows": len(table),
        "sensors": [c for c in table.columns if c.split("|", 1)[0] in KINDS],
        "healthy_events": int(healthy.sum()),
        "healthy_from": table.attrs.get("healthy_from", ""),
        "threshold": res.threshold,
        "events": events.to_dict("records"),
        "alarms": [{k: a[k] for k in ("time", "sensors", "explanation", "inspect") if k in a} for a in res.alarms],
        "sensor_faults": res.sensor_faults,
        "sensors_set_aside": res.set_aside,
        "warnings": det.get("warnings", []) if isinstance(det, dict) else [],
        "corrected_for": res.adjusted_for,
        "readings_as_shares": shares_only,
        "sensor_scores": _scores(res.sensor_scores, len(table)),
    })  # fmt: skip
    if (
        shares_only
    ):  # the monitor words "shape" features as vibration; here they are shares of the load
        result = _reword(result)
    return result


def _scores(scores: pd.DataFrame, n: int) -> dict[str, Any]:
    """Each sensor's score at each event (rows in event order), rounded; at most 60 sensors, the most moved first."""
    if scores is None or scores.empty:
        return {"sensors": [], "values": [[] for _ in range(n)]}
    s = scores.astype(float).abs()
    keep = s.max().sort_values(ascending=False).index[:60]
    vals = s[keep].round(2)
    return {"sensors": [str(c) for c in keep],
            "values": [[None if not np.isfinite(v) else float(v) for v in row] for row in vals.to_numpy()]}  # fmt: skip


def _reword(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _reword(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_reword(x) for x in v]
    if isinstance(v, str):
        v = re.sub(
            r"(\S+) moves (\d+%) (more|less) in the main vibration",
            r"\1 carries \2 \3 of the load than while healthy",
            v,
        )
        return v.replace(
            "change in its share of the main vibration shape", "change in its share of the load"
        )
    return v
