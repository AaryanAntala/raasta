"""Simulated monitoring records with known behaviour, for the bridge monitor's tests.

A bascule leaf opens to 74° and closes again; six strain gauges follow the angle, each with its own size. Every
record can add a resting offset (temperature), a bridge-wide load factor (wind, counterweight), noise, a
redistribution between two gauges (a crack), an erratic gauge or a dead one. A vibrating deck with six
accelerometers gives a mode at a known frequency and shape.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from raasta.shm.records import Channel, Record

FS = 50.0
GAUGES = ("G1", "G2", "G3", "G4", "G5", "G6")
SIZE = {"G1": 480.0, "G2": 290.0, "G3": -150.0, "G4": 200.0, "G5": 350.0, "G6": 120.0}
T0 = pd.Timestamp("2025-01-01", tz="UTC")


def angle_track(rest: float = -1.0) -> np.ndarray:
    """Closed 30 s, raise 40 s to 74°, hold 20 s, lower 40 s, closed 20 s (the inclinometer reads negative)."""
    parts = [
        np.zeros(int(30 * FS)),
        np.linspace(0, 74, int(40 * FS)),
        np.full(int(20 * FS), 74.0),
        np.linspace(74, 0, int(40 * FS)),
        np.zeros(int(20 * FS)),
    ]
    return rest - np.concatenate(parts)


def opening(
    k: int,
    rng: np.random.Generator,
    *,
    offset: float = 0.0,
    common: float = 1.0,
    gain: dict[str, float] | None = None,
    lower_gain: dict[str, float] | None = None,
    noise: float = 1.5,
    dead: tuple[str, ...] = (),
    jump: dict[str, float] | None = None,
    state: str = "healthy",
    temperature: float | None = None,
    temp_gain: dict[str, float] | None = None,
) -> Record:
    gain = dict(gain or {})
    lower_gain = lower_gain or {}
    air = 5.0 + offset / 10.0 if temperature is None else temperature
    for g, per_degree in (temp_gain or {}).items():  # a member that carries more as the air warms
        gain[g] = gain.get(g, 1.0) * (1.0 + per_degree * (air - 5.0))
    jump = jump or {}
    ang = angle_track() + rng.normal(0, 0.01, size=len(angle_track()))
    theta = np.abs(ang + 1.0)
    rising = np.zeros(len(theta), dtype=bool)
    rising[int(30 * FS) : int(70 * FS)] = True
    cols = []
    for g in GAUGES:
        shape = SIZE[g] * (theta / 74.0) ** 1.5
        f = common * gain.get(g, 1.0)
        fl = f * lower_gain.get(g, 1.0)
        resp = np.where(
            rising, shape * f, shape * fl * 0.98
        )  # lowering a little under raising (friction)
        x = (
            500.0
            + offset
            + resp
            + rng.normal(0, noise, len(theta))
            + jump.get(g, 0.0) * (theta / 74.0)
        )
        if g in dead:
            x = np.full(len(theta), 512.0)
        cols.append(x)
    temp = np.full(len(theta), air)
    channels = [Channel(g, "strain", "µm/m", f"member {g}") for g in GAUGES]
    channels += [Channel("Inc", "angle", "deg"), Channel("T", "temperature", "°C")]
    data = np.column_stack([*cols, ang, temp])
    return Record(f"r{k:03d}", T0 + pd.Timedelta(hours=6 * k), FS, channels, data, state=state)


def bascule_series(
    n_healthy: int = 40,
    n_damaged: int = 8,
    *,
    seed: int = 1,
    common_sd: float = 0.015,
    damage: dict[str, float] | None = None,
    **kw: object,
) -> list[Record]:
    """``n_healthy`` openings, then ``n_damaged`` with ``damage`` gains (default: G1 +6 %, G2 -8 %)."""
    rng = np.random.default_rng(seed)
    damage = {"G1": 1.06, "G2": 0.92} if damage is None else damage
    out = []
    for k in range(n_healthy + n_damaged):
        hurt = k >= n_healthy
        out.append(
            opening(
                k,
                rng,
                offset=float(rng.normal(0, 30)),
                common=float(rng.normal(1.0, common_sd)),
                gain=damage if hurt else None,
                state="damaged" if hurt else "healthy",
                **kw,  # type: ignore[arg-type]
            )
        )
    return out


# --------------------------------------------------------------------------------------------
# vibration
# --------------------------------------------------------------------------------------------
SENSORS = ("A1", "A2", "A3", "A4", "A5", "A6")
SHAPE = np.array([0.2, 0.5, 0.8, 1.0, 0.8, 0.5])


def deck_record(
    k: int,
    rng: np.random.Generator,
    *,
    f0: float = 8.0,
    shape: np.ndarray | None = None,
    dead: tuple[str, ...] = (),
    state: str = "healthy",
    fs: float = 128.0,
    seconds: float = 60.0,
) -> Record:
    """A lightly damped mode at ``f0`` driven by random traffic, seen by six accelerometers, plus noise."""
    n = int(fs * seconds)
    t = np.arange(n) / fs
    drive = rng.normal(0, 1, n)
    # second-order resonator excited by the drive (damping 2 %)
    w, z = 2 * np.pi * f0, 0.02
    y = np.zeros(n)
    v = 0.0
    dt = 1 / fs
    for i in range(1, n):
        a = drive[i] - 2 * z * w * v - w * w * y[i - 1]
        v += a * dt
        y[i] = y[i - 1] + v * dt
    y /= np.std(y)
    sh = SHAPE if shape is None else shape
    data = np.column_stack([sh[j] * y + rng.normal(0, 0.05, n) for j in range(len(SENSORS))])
    for d in dead:
        data[:, SENSORS.index(d)] = 0.0
    channels = [Channel(s, "acceleration", "m/s2", f"deck point {s}") for s in SENSORS]
    del t
    return Record(f"d{k:03d}", T0 + pd.Timedelta(minutes=10 * k), fs, channels, data, state=state)
