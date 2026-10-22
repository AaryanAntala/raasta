"""Dataset readers on small hand-made files, and the monitor on the real public datasets when they are present.

The real-data tests pin what the monitor found on 21 Oct 2026 (``docs/bridge_monitoring.md``). They skip when the
data is not downloaded (``data/raw/shm/``; see the doc for the links) and are marked slow.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from raasta.shm.readers import read_vanersborg, read_vanersborg_folder, vanersborg_state

ROOT = Path(__file__).resolve().parents[2]
VANERSBORG = ROOT / "data" / "raw" / "shm" / "vanersborg" / "csv"
ROUTE345 = ROOT / "data" / "raw" / "shm" / "route345" / "Rt345Bridge.h5"


def write_vanersborg_csv(path: Path, n: int = 400) -> None:
    cols = ["", "ts", "id", *(f"ch_{i}" for i in range(1, 31)), "fileid", "event"]
    t0 = pd.Timestamp("2023-03-01T08:00:00")
    rows = []
    for k in range(n):
        vals = [400.0 + i for i in range(1, 17)] + [471.0] + [0.01, 0.02, 0.03, 0.04, 0.05]
        vals += [-1.0e6, -1.0e6, -1.05, 471.0, 1.67e9, 6.0, 1.8, -2.5]
        rows.append(
            [k, (t0 + pd.Timedelta(milliseconds=5 * k)).isoformat(), 1000 + k, *vals, 1, "none"]
        )
    df = pd.DataFrame(rows, columns=cols)
    df.loc[10, "ch_22"] = 8.0e15  # the faulted accelerometer of the fracture file
    df.loc[11, "ch_5"] = -1.0e6  # a logger fill value on a gauge
    df.to_csv(path, index=False)


def test_vanersborg_reader(tmp_path: Path) -> None:
    p = tmp_path / "2023_03_01T08_00_00.csv"
    write_vanersborg_csv(p)
    r = read_vanersborg(p, "healthy")
    assert r.fs == 200.0 and r.n == 400 and r.start == pd.Timestamp("2023-03-01T08:00:00", tz="UTC")
    assert r.names("strain") == [f"SG{i}" for i in range(1, 17)]
    assert r.names("acceleration") == ["A1", "A2", "A3", "A4", "A5"]
    assert r.names("angle") == ["Inc"] and r.names("temperature") == ["Tair"]
    assert r.series("SG9")[0] == 409.0 and r.channel("SG9").location == "counterweight truss"
    assert np.isnan(r.series("A5")[10]) and np.isnan(r.series("SG5")[11])
    assert r.meta["faulty_samples"] == "2"
    assert r.series("Inc")[0] == -1.05


def test_vanersborg_states_by_file_name(tmp_path: Path) -> None:
    assert vanersborg_state("2023_03_09T21_53_28") == "healthy"
    assert vanersborg_state("2023_03_09T23_45_25") == "fracture"
    assert vanersborg_state("2023_03_10T08_34_30") == "cracked"
    for stem in ("2023_03_01T08_00_00", "2023_03_10T08_34_30"):
        write_vanersborg_csv(tmp_path / f"{stem}.csv", n=20)
    (tmp_path / "notes.csv").write_text("not a data file", encoding="utf-8")
    recs = read_vanersborg_folder(tmp_path)
    assert [(r.record_id, r.state) for r in recs] == [
        ("2023_03_01T08_00_00", "healthy"),
        ("2023_03_10T08_34_30", "cracked"),
    ]


# --------------------------------------------------------------------------------------------
# real data (slow; skipped when not downloaded)
# --------------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.skipif(not VANERSBORG.is_dir(), reason="Vänersborg data not downloaded")
def test_vanersborg_fracture_is_found_at_its_member() -> None:
    from raasta.shm.evaluate import evaluate_vanersborg

    m = evaluate_vanersborg(VANERSBORG).metrics
    assert m["false_alarms"] == 0
    assert m["detected"] and set(m["alarm_sensors"]) <= {"SG9", "SG10"}
    assert m["hours_from_fracture_to_alarm"] < 24
    assert "SG11" in m["sensors_set_aside"]
    assert "SG12" in m["sensor_faults"]


@pytest.mark.slow
@pytest.mark.skipif(not ROUTE345.is_file(), reason="Route 345 data not downloaded")
def test_route345_dead_sensor_is_a_fault_and_no_false_alarm() -> None:
    pytest.importorskip("h5py")
    from raasta.shm.evaluate import evaluate_route345

    m = evaluate_route345(ROUTE345).metrics
    assert m["healthy_flagged"] == 0
    assert sorted(f["sensor"] for f in m["sensor_faults"]) == ["A14y", "A14z"]
    # 5 of 6 damage cases alarmed; only the partial bolt removal (damage 3) is missed (docs/bridge_monitoring.md)
    alarmed = {s["state"] for s in m["states"] if s["alarm"]}
    assert alarmed == {"damage_1", "damage_2", "damage_4", "damage_5", "damage_6"}
    report = evaluate_route345(ROUTE345).assessment.detectability
    assert report["healthy_sessions"] == 2 and any(
        "only 2 session" in w for w in report["warnings"]
    )
