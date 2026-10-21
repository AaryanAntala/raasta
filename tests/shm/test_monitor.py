"""The bridge monitor on simulated records with known behaviour: what must and must not raise an alarm."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from raasta.shm import ShmConfig, assess, opening_signatures, vibration_table
from raasta.shm.features import opening_events, resting_angle, sensor_faults, vibration_features
from raasta.shm.records import Channel, Record
from tests.shm.sim import FS, GAUGES, SHAPE, angle_track, bascule_series, deck_record, opening

CFG = ShmConfig()


def table_of(records: list[Record]) -> pd.DataFrame:
    return pd.concat([opening_signatures(r, CFG) for r in records], ignore_index=True)


def run(records: list[Record], n_healthy: int = 20, cfg: ShmConfig = CFG):  # type: ignore[no-untyped-def]
    t = table_of(records)
    return assess(t, pd.Series(t.index < n_healthy), cfg, {g: "µm/m" for g in GAUGES})


# --------------------------------------------------------------------------------------------
# records and openings
# --------------------------------------------------------------------------------------------
def test_record_checks_its_shape() -> None:
    ch = [Channel("a", "strain", "µm/m"), Channel("b", "strain", "µm/m")]
    with pytest.raises(ValueError, match="shape"):
        Record("x", pd.Timestamp(0, tz="UTC"), 10.0, ch, np.zeros((5, 3)))
    with pytest.raises(ValueError, match="repeated"):
        Record("x", pd.Timestamp(0, tz="UTC"), 10.0, [ch[0], ch[0]], np.zeros((5, 2)))
    with pytest.raises(ValueError, match="positive"):
        Record("x", pd.Timestamp(0, tz="UTC"), 0.0, ch, np.zeros((5, 2)))


def test_opening_found_from_an_offset_inclinometer() -> None:
    a = angle_track(rest=-1.05)
    assert resting_angle(a, CFG) == pytest.approx(-1.05)
    events = opening_events(a - resting_angle(a, CFG), FS, CFG)
    assert len(events) == 1
    s, e = events[0]
    # an opening counts from 2° beyond rest: 2/74 of the 40 s raise after the leaf starts, likewise when it closes
    assert s / FS == pytest.approx(30.0 + 40 * 2 / 74, abs=0.05)
    assert e / FS == pytest.approx(130.0 - 40 * 2 / 74, abs=0.05)


def test_two_openings_close_together_are_one_event() -> None:
    move = angle_track()[int(30 * FS) : int(130 * FS)] + 1.0  # raise, hold, lower (from rest)
    closed = np.zeros(int(10 * FS))

    def n_events(gap_s: float) -> int:
        gap = np.zeros(int(gap_s * FS))
        return len(opening_events(np.concatenate([closed, move, gap, move, closed]), FS, CFG))

    # the leaf is under 2° for about 1.1 s at each end of a movement, so a 1 s stop leaves a 3.2 s gap
    assert n_events(1.0) == 1  # under the 5 s merge gap
    assert n_events(30.0) == 2


def test_signature_ignores_the_resting_level() -> None:
    """Temperature moves the closed reading of every gauge; the change on opening must not move."""
    a = table_of([opening(0, np.random.default_rng(3), offset=0.0)])
    b = table_of([opening(0, np.random.default_rng(3), offset=60.0)])
    cols = [c for c in a.columns if c.startswith("strain|")]
    assert len(cols) > 50
    np.testing.assert_allclose(a[cols].to_numpy(), b[cols].to_numpy(), atol=1e-9)
    # and the signature follows the gauge: G1 at 70-75° while raising is near 480 x (72.5/74)^1.5
    assert a["strain|G1|raise|70"].iloc[0] == pytest.approx(480 * (72.5 / 74) ** 1.5, rel=0.03)


# --------------------------------------------------------------------------------------------
# alarms
# --------------------------------------------------------------------------------------------
def test_load_moving_between_members_raises_an_alarm_at_them() -> None:
    res = run(bascule_series(40, 8))
    ev = res.events
    assert not ev.loc[(~ev.baseline) & (ev.state == "healthy"), "unusual"].any()
    damaged = ev[ev.state == "damaged"]
    assert damaged["unusual"].all()
    assert len(res.alarms) == 1
    alarm = res.alarms[0]
    assert (
        alarm["record_id"] == "r041"
    )  # the second damaged opening: the same sensor twice in a row
    assert set(alarm["sensors"]) <= {"G1", "G2"}
    assert (
        "G1 carries more load" in alarm["explanation"]
        or "G2 carries less load" in alarm["explanation"]
    )
    assert "member G" in alarm["inspect"] or alarm["inspect"].startswith("Inspect the members at G")


def test_bridge_wide_change_is_not_damage() -> None:
    """Every member carrying a few per cent more together (wind, counterweight) follows the healthy pattern."""
    res = run(bascule_series(40, 8, damage={g: 1.04 for g in GAUGES}, common_sd=0.02))
    assert res.alarms == []
    assert not res.events.loc[~res.events.baseline, "unusual"].any()


def test_change_in_one_direction_only_is_not_flagged() -> None:
    rng = np.random.default_rng(5)
    recs = bascule_series(40, 0)
    recs += [opening(40 + k, rng, lower_gain={"G1": 1.08}, state="damaged") for k in range(4)]
    res = run(recs)
    assert res.alarms == []


def test_single_odd_opening_does_not_alarm() -> None:
    rng = np.random.default_rng(6)
    recs = bascule_series(40, 0)
    recs.insert(30, opening(99, rng, gain={"G1": 1.06, "G2": 0.92}, state="damaged"))
    res = run(recs)
    odd = res.events[res.events.record_id == "r099"]
    assert odd["unusual"].all() and res.alarms == []


def test_erratic_gauge_is_set_aside() -> None:
    rng = np.random.default_rng(7)
    recs = []
    for k in range(40):
        # usually right, now and then off by a lot (like Vänersborg's SG11)
        j = {"G6": float(rng.choice([0.0, 250.0, -250.0], p=[0.8, 0.1, 0.1]))}
        recs.append(opening(k, rng, offset=float(rng.normal(0, 30)), jump=j))
    res = run(recs)
    assert "G6" in res.set_aside and "erratic" in res.set_aside["G6"]
    assert not any("G6" in a["sensors"] for a in res.alarms)


def test_dead_gauge_is_a_sensor_fault_not_damage() -> None:
    rng = np.random.default_rng(8)
    recs = bascule_series(40, 0)
    recs += [opening(40 + k, rng, dead=("G5",)) for k in range(4)]
    res = run(recs)
    assert res.alarms == []
    (fault,) = res.sensor_faults
    assert fault["sensor"] == "G5" and fault["events"] == 4 and "flat" in fault["reason"]


def test_monitor_never_reads_the_state_column() -> None:
    t = table_of(bascule_series(30, 6))
    healthy = pd.Series(t.index < 20)
    a = assess(t, healthy, CFG).events
    b = assess(t.assign(state="unknown"), healthy, CFG).events
    cols = ["score", "unusual", "alarm", "top_sensors", "explanation"]
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_threshold_comes_from_the_healthy_period_only() -> None:
    recs = bascule_series(40, 8)
    t = table_of(recs)
    healthy = pd.Series(t.index < 20)
    with_damage = assess(t, healthy, CFG)
    without = assess(t.iloc[:40], healthy.iloc[:40], CFG)
    assert with_damage.threshold == without.threshold >= CFG.threshold
    assert with_damage.common_modes == without.common_modes


def test_healthy_period_too_short() -> None:
    t = table_of(bascule_series(6, 0))
    with pytest.raises(ValueError, match="at least 5"):
        assess(t, pd.Series(t.index < 4), CFG)


# --------------------------------------------------------------------------------------------
# vibration
# --------------------------------------------------------------------------------------------
def test_vibration_frequency_and_shape() -> None:
    f = vibration_features(
        deck_record(0, np.random.default_rng(1)), ShmConfig(mode_search_hz=(4, 15)), reference="A4"
    )
    assert f["freq|mode1"] == pytest.approx(8.0, abs=0.08)
    shape = np.array([f[f"shape|A{i}"] for i in range(1, 7)])
    np.testing.assert_allclose(shape, SHAPE / np.linalg.norm(SHAPE), atol=0.02)


def test_vibration_shape_change_found_at_its_sensor() -> None:
    rng = np.random.default_rng(2)
    cfg = ShmConfig(mode_search_hz=(4, 15))
    changed = SHAPE.copy()
    changed[1] *= 0.6  # A2 moves less: a stiffer or restrained point
    recs = [deck_record(k, rng) for k in range(8)] + [
        deck_record(8 + k, rng, shape=changed, state="damaged") for k in range(3)
    ]
    t = vibration_table(recs, cfg, reference="A4")
    res = assess(t, t.state == "healthy", cfg)
    assert res.alarms and res.alarms[0]["sensors"][0] == "A2"
    assert "A2 moves" in res.alarms[0]["explanation"] and "less" in res.alarms[0]["explanation"]


def test_dead_accelerometer_is_a_fault_not_a_shape_change() -> None:
    rng = np.random.default_rng(3)
    cfg = ShmConfig(mode_search_hz=(4, 15))
    recs = [deck_record(k, rng) for k in range(8)] + [
        deck_record(8 + k, rng, dead=("A3",)) for k in range(3)
    ]
    assert sensor_faults(recs[-1], list(recs[-1].names()), cfg) == {"A3": "flat: no output"}
    t = vibration_table(recs, cfg, reference="A4")
    res = assess(t, t.state == "healthy", cfg)
    assert res.alarms == []
    assert [f["sensor"] for f in res.sensor_faults] == ["A3"]


def test_neighbour_pairs_and_ratios() -> None:
    """Two girders (y = 0 and 2 m) seen at two sections (x = 2 and 6 m): pairs form within a section and axis,
    and the ratio is log10 of the amplitude ratio."""
    from raasta.shm.features import neighbour_pairs, neighbour_ratios

    rng = np.random.default_rng(4)
    n, fs = 128 * 30, 128.0
    base = np.sin(2 * np.pi * 10.0 * np.arange(n) / fs) + rng.normal(0, 0.01, n)
    amps = {"S1": 1.0, "S2": 0.5, "S3": 1.0, "S4": 2.0}
    pos = {
        "S1": (2.0, 0.0, 0.0),
        "S2": (2.05, 2.0, 0.0),
        "S3": (6.0, 0.0, 0.0),
        "S4": (6.0, 2.0, 0.0),
    }
    channels = [Channel(s, "acceleration", "g", "", pos[s], "z") for s in amps]
    channels.append(
        Channel("S5", "acceleration", "g", "", (6.0, 4.0, 0.0), "y")
    )  # other axis: no pair
    data = np.column_stack([amps[s] * base for s in amps] + [base])
    rec = Record("n", pd.Timestamp(0, tz="UTC"), fs, channels, data)
    assert neighbour_pairs(rec, rec.names(), CFG) == [("S1", "S2"), ("S3", "S4")]
    r = neighbour_ratios(rec, CFG)
    assert r["trans|S1~S2|5-15"] == pytest.approx(np.log10(1 / 0.5), abs=0.01)
    assert r["trans|S3~S4|5-15"] == pytest.approx(np.log10(1 / 2.0), abs=0.01)
    assert not any("S5" in k for k in r)


# --------------------------------------------------------------------------------------------
# frequency bands, covariates, what the monitor can see
# --------------------------------------------------------------------------------------------
def neighbour_table(
    n_healthy: int, shifted: dict[str, float], n_after: int = 4, seed: int = 0
) -> pd.DataFrame:
    """Neighbour ratios of four pairs in three bands; after the healthy events, the given features move."""
    rng = np.random.default_rng(seed)
    cols = [f"trans|P{p}~Q{p}|{b}" for p in range(4) for b in ("5-15", "15-30", "30-50")]
    rows = []
    for k in range(n_healthy + n_after):
        row = {c: 0.1 * p + rng.normal(0, 0.02) for p, c in enumerate(cols)}
        if k >= n_healthy:
            row.update({c: row[c] + d for c, d in shifted.items()})
        rows.append({"record_id": f"t{k}", "event": 0, "time": pd.Timestamp("2025-01-01", tz="UTC")
                     + pd.Timedelta(hours=k), "state": "damaged" if k >= n_healthy else "healthy", **row})  # fmt: skip
    return pd.DataFrame(rows)


def test_a_change_in_one_frequency_band_is_enough() -> None:
    """A neighbour ratio changing in one band only (local damage often shows at high frequency) counts."""
    t = neighbour_table(12, {"trans|P2~Q2|30-50": 0.4})
    res = assess(t, t.state == "healthy", CFG)
    assert res.alarms and res.alarms[0]["sensors"][0] == "P2~Q2"
    assert "30-50 Hz" in res.alarms[0]["explanation"]


def test_temperature_effect_seen_while_healthy_is_not_damage() -> None:
    """G1 carries 1 % more per °C, G2 1 % less. Healthy openings at 0-10 °C; later ones at 12-16 °C without
    damage. The healthy period already shows this pattern, so the common-pattern step absorbs it; corrected for
    temperature explicitly the result is the same, and the report says the later openings were warmer than any
    healthy one. (The trade-off: damage that looked exactly like a weather pattern would be absorbed too.)"""
    rng = np.random.default_rng(11)
    tg = {"G1": 0.01, "G2": -0.01}
    recs = [opening(k, rng, temperature=float(rng.uniform(0, 10)), temp_gain=tg) for k in range(30)]
    recs += [
        opening(30 + k, rng, temperature=float(rng.uniform(12, 16)), temp_gain=tg) for k in range(6)
    ]
    t = table_of(recs)
    healthy = pd.Series(t.index < 30)
    plain = assess(t, healthy, CFG)
    fixed = assess(t, healthy, CFG, covariates=["temperature"])
    assert plain.alarms == [] and fixed.alarms == []
    assert "temperature" in fixed.adjusted_for and fixed.adjusted_for["temperature"].startswith(
        "straight line"
    )
    assert any(
        "outside the healthy temperature range" in w for w in fixed.detectability["warnings"]
    )
    # damage on top of the warm weather is still found
    recs += [
        opening(36 + k, rng, temperature=14.0, temp_gain=tg, gain={"G3": 1.08}) for k in range(3)
    ]
    t = table_of(recs)
    found = assess(t, pd.Series(t.index < 30), CFG, covariates=["temperature"])
    assert found.alarms and found.alarms[0]["sensors"][0] == "G3"


def test_unknown_covariate_column() -> None:
    t = table_of(bascule_series(10, 0))
    with pytest.raises(KeyError, match="humidity"):
        assess(t, pd.Series(t.index < 8), CFG, covariates=["humidity"])


def test_category_covariate_compares_like_with_like() -> None:
    """Two lanes load the members differently; a third lane never seen while healthy cannot be judged."""
    rng = np.random.default_rng(12)
    lanes = {"east": {"G1": 1.05, "G2": 0.95}, "west": {"G1": 0.95, "G2": 1.05}, "middle": {}}
    recs, lane = [], []
    for k in range(40):
        ln = "east" if k % 2 else "west"
        recs.append(opening(k, rng, gain=lanes[ln]))
        lane.append(ln)
    for k in range(4):
        recs.append(opening(40 + k, rng, gain=lanes["middle"]))
        lane.append("middle")
    t = table_of(recs).assign(lane=lane)
    res = assess(t, pd.Series(t.index < 40), CFG, covariates=["lane"])
    assert res.events.loc[res.events.index >= 40, "score"].isna().all()  # not judged
    assert res.alarms == []
    assert "east" in res.adjusted_for["lane"] and "middle" not in res.adjusted_for["lane"]


def test_detectability_report() -> None:
    res = run(bascule_series(40, 8))
    d = res.detectability
    assert d["healthy_events"] == 20 and d["healthy_sessions"] == 20  # openings 6 h apart
    assert set(d["smallest_detectable_change"]) == set(GAUGES)
    assert d["smallest_detectable_change"]["G1"].endswith("change in the load it carries")
    # a single healthy session over one hour is warned of
    short = neighbour_table(8, {})
    short["time"] = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(
        np.arange(len(short)) * 5, unit="min"
    )
    r = assess(short, short.state == "healthy", CFG)
    assert r.detectability["healthy_sessions"] == 1
    assert any("only 1 session" in w for w in r.detectability["warnings"])
