"""Running the monitor on the two public datasets and measuring how it did against the known states.

The monitor itself never sees the states; they are compared with its output only here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from raasta.shm.config import ShmConfig
from raasta.shm.features import free_vibration_table, opening_signatures, vibration_table
from raasta.shm.monitor import Assessment, assess
from raasta.shm.readers import read_route345, read_vanersborg, vanersborg_state


@dataclass
class Evaluation:
    assessment: Assessment
    table: pd.DataFrame
    metrics: dict[str, Any]


def vanersborg_table(folder: Path, cfg: ShmConfig) -> pd.DataFrame:
    parts = []
    for p in sorted(Path(folder).glob("*.csv")):
        parts.append(opening_signatures(read_vanersborg(p, vanersborg_state(p.stem)), cfg))
    if not parts:
        raise FileNotFoundError(f"no Vänersborg CSV files in {folder}")
    return pd.concat(parts, ignore_index=True)


def evaluate_vanersborg(
    folder: Path | None = None,
    healthy_until: str = "2023-03-01",
    cfg: ShmConfig | None = None,
    table: pd.DataFrame | None = None,
) -> Evaluation:
    """Healthy period: openings before ``healthy_until`` (UTC). The fracture formed during the opening that starts
    2023-03-09 23:45; openings after it are cracked."""
    cfg = cfg or ShmConfig()
    if table is None:
        if folder is None:
            raise ValueError("give the folder of Vänersborg CSV files or a feature table")
        table = vanersborg_table(folder, cfg)
    table = table.reset_index(drop=True)
    healthy = (table["time"] < pd.Timestamp(healthy_until, tz="UTC")) & (
        table["state"] == "healthy"
    )
    units = {f"SG{i}": "µm/m" for i in range(1, 17)}
    locations = {"SG9": "counterweight truss", "SG10": "counterweight truss"}
    res = assess(table, healthy, cfg, units, locations)
    ev = res.events
    after_training = ev[~ev["baseline"]]
    h = after_training[after_training["state"] == "healthy"]
    c = after_training[after_training["state"].isin(["fracture", "cracked"])]
    fracture_time = ev.loc[ev["state"] == "fracture", "time"].min()
    false_alarms = [a for a in res.alarms if pd.Timestamp(a["time"]) < fracture_time]
    true_alarms = [a for a in res.alarms if pd.Timestamp(a["time"]) >= fracture_time]
    first = true_alarms[0] if true_alarms else None
    openings_to_alarm = (
        int(((ev["time"] >= fracture_time) & (ev["time"] <= pd.Timestamp(first["time"]))).sum())
        if first
        else None
    )
    metrics = {
        "healthy_period_until": healthy_until,
        "healthy_period_openings": int(healthy.sum()),
        "healthy_test_openings": len(h),
        "healthy_test_flagged": int(h["unusual"].sum()),
        "false_alarms": len(false_alarms),
        "openings_from_fracture_on": len(c),  # the opening in which it formed, and those after
        "openings_from_fracture_on_flagged": int(c["unusual"].sum()),
        "detected": first is not None,
        "first_alarm": None if first is None else str(first["time"]),
        "alarm_sensors": None if first is None else first["sensors"],
        "openings_to_alarm": openings_to_alarm,  # counting the fracture opening and the alarm opening
        "hours_from_fracture_to_alarm": None
        if first is None
        else round((pd.Timestamp(first["time"]) - fracture_time).total_seconds() / 3600, 1),
        "threshold": res.threshold,
        "common_patterns_removed": res.common_modes,
        "sensors_set_aside": res.set_aside,
        "sensor_faults": [f["sensor"] for f in res.sensor_faults],
    }
    return Evaluation(res, table, metrics)


def route345_table(
    path: Path,
    cfg: ShmConfig | None = None,
    reference: str = "A15z",
    axes: tuple[str, ...] = ("y", "z"),
    neighbours: bool = True,
    free: bool = False,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict[str, Any]]]:
    """Feature table of Route 345 (one row per test, or per free-vibration window with ``free``), the place of each
    sensor and sensor pair, and each state's recorded damage."""
    cfg = cfg or ShmConfig(mode_search_hz=(5.0, 15.0))
    records = read_route345(path, axes=axes)
    if reference not in records[0].names():
        reference = records[0].names()[0]
    if free:
        table = free_vibration_table(records, cfg, reference=reference, neighbours=neighbours)
    else:
        table = vibration_table(records, cfg, reference=reference, neighbours=neighbours)
    side = {"y": "sideways", "z": "vertical"}
    locations = {}
    for c in records[0].channels:
        locations[c.name] = c.location + (f", {side[c.axis]}" if c.axis in side else "")
    for col in table.columns:
        if col.startswith("trans|"):
            a, b = col.split("|")[1].split("~")
            locations[f"{a}~{b}"] = f"between {locations.get(a, a)} and {locations.get(b, b)}"
    meta = {str(r.state): dict(r.meta) for r in records}
    return table, locations, meta


def evaluate_route345(
    path: Path | None = None,
    cfg: ShmConfig | None = None,
    reference: str = "A15z",
    axes: tuple[str, ...] = ("y", "z"),
    neighbours: bool = True,
    free: bool = False,
    prepared: tuple[pd.DataFrame, dict[str, str], dict[str, dict[str, Any]]] | None = None,
) -> Evaluation:
    """Healthy: the baseline states. Events are whole tests, or with ``free`` the free-vibration windows after
    each vehicle pass. A damage state is detected when the monitor alarms within it (the same sensor unusual
    in two of its events in a row). ``prepared`` is the output of ``route345_table``, to skip reading the file."""
    cfg = cfg or ShmConfig(mode_search_hz=(5.0, 15.0))
    if prepared is None:
        if path is None:
            raise ValueError("give the Route 345 file or a prepared feature table")
        prepared = route345_table(path, cfg, reference, axes, neighbours, free)
    table, locations, meta = prepared
    healthy = table["state"].str.startswith("baseline")
    res = assess(table, healthy, cfg, locations=locations)
    ev = res.events
    states: list[dict[str, Any]] = []
    for key, g in ev[~ev["baseline"]].groupby("state", sort=False):
        state = str(key)
        flagged = g[g["unusual"]]
        states.append(
            {
                "state": state,
                "damage": meta[state].get("damage_state", ""),
                "location": meta[state].get("damage_location", ""),
                "tests": len(g),
                "flagged": len(flagged),
                "alarm": bool(g["alarm"].any()),
                "top_sensors": sorted({s for t in g["top_sensors"] for s in t.split(",") if s}),
                "max_score": float(g["score"].max()),
            }
        )
    metrics = {
        "healthy_tests": int(healthy.sum()),
        "healthy_flagged": int(ev.loc[healthy, "unusual"].sum()),
        "states": states,
        "damage_states_alarmed": sum(bool(s["alarm"]) for s in states),
        "threshold": res.threshold,
        "common_patterns_removed": res.common_modes,
        "sensor_faults": res.sensor_faults,
    }
    return Evaluation(res, table, metrics)
