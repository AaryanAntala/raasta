"""Features that describe how a bridge carries a known load, one row per event.

Load-sharing signature (movable bridges)
----------------------------------------
While a bascule leaf opens, the load in each truss member follows the opening angle. For every strain gauge the
signature is the strain change from the closed position at each angle band, separately while raising and while
lowering (friction makes the two differ). Strain is measured from the gauge's own closed reading just before the
opening, so slow temperature drift of the resting level cancels out; on the Vänersborg data the resting level of
one gauge moves by 55 µm/m with the weather while its opening change stays within a few µm/m. A crack moves load
from one member to its neighbours, which changes these signatures where the load went.

Feature names are ``strain|<gauge>|<raise or lower>|<bin start in degrees>``.

Vibration (any bridge with accelerometers)
------------------------------------------
The strongest resonance in the search band, from the averaged spectrum of all accelerometers, and the operating
shape at that resonance: the in-phase part of each sensor's cross-spectrum with a reference sensor, normalised to
length one. Names: ``freq|mode1`` and ``shape|<sensor>``. Local damage often moves a frequency by less than the
scatter between tests while it still changes the shape near the damage (Route 345), so both are kept.

Neighbour ratios: for two sensors at the same section of the span on neighbouring girders (from the channels'
positions), how strongly one vibrates relative to the other in each frequency band: ``log10`` of the amplitude
ratio, named ``trans|<sensor>~<neighbour>|<band>``. Cross-frames and diaphragms make neighbouring girders share
load; loosening them changes this ratio where they were. The ratio also cancels the size of the vehicle.
"""

from __future__ import annotations

import warnings
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import csd, find_peaks, welch

from raasta.shm.config import ShmConfig
from raasta.shm.records import Record

DIRECTIONS = ("raise", "lower")


def sensor_faults(record: Record, names: list[str], cfg: ShmConfig) -> dict[str, str]:
    """Sensors that cannot be trusted in this record: flat (no output), or mostly missing. A dead sensor reads
    as "this part stopped moving", which looks like damage; on Route 345 accelerometer A14 recorded nothing in
    all four tests of the last damage state."""
    out: dict[str, str] = {}
    x = record.block(names)
    missing = np.mean(~np.isfinite(x), axis=0)
    with warnings.catch_warnings():  # an all-missing channel is reported below, not warned about
        warnings.simplefilter("ignore", RuntimeWarning)
        spread = np.nanstd(x, axis=0)
        typical = float(np.nanmedian(spread)) if np.isfinite(spread).any() else 0.0
    for n, miss, sd in zip(names, missing, spread, strict=True):
        if miss > cfg.max_missing_share:
            out[n] = f"{miss:.0%} of samples missing"
        elif not np.isfinite(sd) or sd <= cfg.flat_share * typical or sd == 0.0:
            out[n] = "flat: no output"
    return out


def feature_unit(name: str) -> str:
    """The sensor a feature belongs to (``strain|SG10|raise|60`` -> ``SG10``)."""
    parts = name.split("|")
    return parts[1] if len(parts) > 1 and parts[0] in ("strain", "shape", "trans") else parts[0]


def feature_group(name: str) -> str:
    return name.split("|", 1)[0]


# --------------------------------------------------------------------------------------------
# openings
# --------------------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [start, end) where ``mask`` is true."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def resting_angle(angle: np.ndarray, cfg: ShmConfig) -> float:
    """The closed reading of the inclinometer (not exactly zero: offset and temperature)."""
    near = angle[np.abs(np.nan_to_num(angle, nan=np.inf)) < cfg.rest_search_deg]
    return float(np.median(near)) if len(near) else 0.0


def opening_events(angle: np.ndarray, fs: float, cfg: ShmConfig) -> list[tuple[int, int]]:
    """Openings as index ranges: the leaf beyond ``open_deg`` from rest, gaps shorter than ``merge_gap_s`` bridged.
    ``angle`` is measured from the resting angle."""
    a = np.abs(angle)
    runs = _runs(np.nan_to_num(a, nan=0.0) > cfg.open_deg)
    merged: list[tuple[int, int]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= cfg.merge_gap_s * fs:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if (e - s) >= cfg.min_event_s * fs]


def _direction(angle: np.ndarray, fs: float, cfg: ShmConfig) -> np.ndarray:
    """+1 while the opening grows, -1 while it shrinks, 0 while held."""
    a = np.abs(pd.Series(angle).interpolate(limit_direction="both").to_numpy())
    w = max(1, int(cfg.smooth_s * fs))
    smooth = pd.Series(a).rolling(w, center=True, min_periods=1).mean().to_numpy()
    speed = np.gradient(smooth) * fs
    out = np.zeros(len(a), dtype=int)
    out[speed > cfg.speed_min_deg_s] = 1
    out[speed < -cfg.speed_min_deg_s] = -1
    return out


def opening_signatures(
    record: Record, cfg: ShmConfig, angle: str | None = None, temperature: str | None = None
) -> pd.DataFrame:
    """One row per opening: identity columns, then the strain signature features."""
    angle = angle or next(iter(record.names("angle")), None)
    if angle is None:
        raise ValueError(f"{record.record_id}: no angle channel")
    temperature = temperature or next(iter(record.names("temperature")), None)
    gauges = record.names("strain")
    faults = sensor_faults(record, gauges, cfg)
    gauges = [g for g in gauges if g not in faults]
    raw = record.series(angle)
    rest = resting_angle(raw, cfg)
    ang = raw - rest
    direction = _direction(ang, record.fs, cfg)
    closed = np.abs(np.nan_to_num(ang, nan=np.inf)) < cfg.closed_deg
    strain = record.block(gauges)
    edges = np.asarray(cfg.angle_bins_deg, dtype=float)
    min_n = int(cfg.min_bin_s * record.fs)
    ref_n = int(cfg.reference_s * record.fs)
    rows: list[dict[str, Any]] = []
    for k, (s, e) in enumerate(opening_events(ang, record.fs, cfg)):
        before = np.arange(max(0, s - ref_n), s)
        after = np.arange(e, min(record.n, e + ref_n))
        ref_idx = before[closed[before]] if closed[before].sum() >= min_n else after[closed[after]]
        row: dict[str, Any] = {
            "record_id": record.record_id,
            "event": k,
            "time": record.start + pd.Timedelta(seconds=s / record.fs),
            "duration_s": (e - s) / record.fs,
            "max_angle_deg": float(np.nanmax(np.abs(ang[s:e]))),
            "temperature": float(np.nanmedian(record.series(temperature)[s:e]))
            if temperature
            else np.nan,
            "state": record.state,
            "rest_angle_deg": rest,
            "reference": "before" if closed[before].sum() >= min_n else "after",
            "faults": "; ".join(f"{k}: {v}" for k, v in faults.items()),
        }
        if len(ref_idx) < min_n:
            row["reference"] = "none"  # no closed position near the opening: cannot zero the gauges
            rows.append(row)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore", RuntimeWarning
            )  # a gauge missing in this record stays NaN
            zero = np.nanmedian(strain[ref_idx], axis=0)
        a = np.abs(ang[s:e])
        d = direction[s:e]
        change = strain[s:e] - zero
        which = np.digitize(a, edges) - 1  # bin i covers [edges[i], edges[i + 1])
        for sign, dname in ((1, "raise"), (-1, "lower")):
            for b in range(len(edges) - 1):
                sel = (d == sign) & (which == b)
                if sel.sum() < min_n:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(change[sel], axis=0)
                for g, v in zip(gauges, med, strict=True):
                    if np.isfinite(v):
                        row[f"strain|{g}|{dname}|{int(edges[b])}"] = float(v)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# vibration
# --------------------------------------------------------------------------------------------
def vibration_features(
    record: Record, cfg: ShmConfig, sensors: list[str] | None = None, reference: str | None = None
) -> dict[str, float]:
    """``freq|mode1`` and ``shape|<sensor>`` for one record (a vehicle pass or an ambient window)."""
    sensors = sensors or record.names("acceleration")
    faults = sensor_faults(record, sensors, cfg)
    sensors = [s for s in sensors if s not in faults]
    x = record.block(sensors)
    keep = np.isfinite(x).all(axis=0)
    sensors = [s for s, k in zip(sensors, keep, strict=True) if k]  # a sensor with gaps is left out
    if len(sensors) < 2:
        return {}
    x = x[:, keep]
    x = x - x.mean(axis=0)
    nper = min(record.n, int(cfg.psd_window_s * record.fs))
    fr, p = welch(x, fs=record.fs, nperseg=nper, axis=0)
    avg = p.mean(axis=1)
    lo, hi = cfg.mode_search_hz
    band = (fr >= lo) & (fr <= hi)
    if not band.any():
        return {}
    idx = np.flatnonzero(band)
    peaks, _ = find_peaks(np.log(avg[idx] + 1e-30))
    if len(peaks) == 0:
        return {}
    top = idx[peaks[np.argmax(avg[idx][peaks])]]
    # interpolate the peak between bins (parabola on the log spectrum)
    f0 = float(fr[top])
    if 0 < top < len(fr) - 1:
        y0, y1, y2 = np.log(avg[top - 1 : top + 2] + 1e-30)
        den = y0 - 2 * y1 + y2
        if den != 0:
            f0 += 0.5 * (y0 - y2) / den * float(fr[1] - fr[0])
    out = {"freq|mode1": f0}
    sel = np.abs(fr - f0) <= cfg.mode_half_band_hz
    ref = sensors.index(reference) if reference in sensors else int(np.argmax(p[top]))
    pref = float(p[sel, ref].sum())
    shape = []
    for i in range(len(sensors)):
        _, c = csd(x[:, i], x[:, ref], fs=record.fs, nperseg=nper)
        shape.append(float(np.real(c[sel].sum())) / pref)
    v = np.asarray(shape)
    v = v / np.linalg.norm(v)
    for s, val in zip(sensors, v, strict=True):
        out[f"shape|{s}"] = float(val)
    return out


def neighbour_pairs(record: Record, names: list[str], cfg: ShmConfig) -> list[tuple[str, str]]:
    """Sensors on neighbouring girders at the same section and axis: sorted across the bridge (position y),
    each with the next one. Sensors without a position have no neighbours."""
    groups: dict[tuple[float, str], list[tuple[float, str]]] = {}
    tol = cfg.pair_position_tol_m
    for n in names:
        c = record.channel(n)
        if c.position is None:
            continue
        x, y, _ = c.position
        key = next((k for k in groups if abs(k[0] - x) <= tol and k[1] == c.axis), (x, c.axis))
        groups.setdefault(key, []).append((y, n))
    pairs: list[tuple[str, str]] = []
    for members in groups.values():
        members.sort()
        pairs += [(a, b) for (_, a), (_, b) in pairwise(members)]
    return pairs


def neighbour_ratios(record: Record, cfg: ShmConfig) -> dict[str, float]:
    """``trans|<sensor>~<neighbour>|<band>`` for every neighbour pair and band (faulty sensors left out)."""
    sensors = record.names("acceleration")
    faults = sensor_faults(record, sensors, cfg)
    ok = [s for s in sensors if s not in faults]
    if len(ok) < 2:
        return {}
    x = record.block(ok)
    keep = np.isfinite(x).all(axis=0)
    ok = [s for s, k in zip(ok, keep, strict=True) if k]
    if len(ok) < 2:
        return {}
    x = x[:, keep] - x[:, keep].mean(axis=0)
    nper = min(record.n, int(cfg.psd_window_s * record.fs))
    fr, p = welch(x, fs=record.fs, nperseg=nper, axis=0)
    col = {s: i for i, s in enumerate(ok)}
    out: dict[str, float] = {}
    for lo, hi in cfg.trans_bands:
        band = (fr >= lo) & (fr < hi)
        if not band.any():
            continue
        power = p[band].sum(axis=0)
        for a, b in neighbour_pairs(record, ok, cfg):
            pa, pb = float(power[col[a]]), float(power[col[b]])
            if pa > 0 and pb > 0:
                out[f"trans|{a}~{b}|{lo:g}-{hi:g}"] = 0.5 * float(np.log10(pa / pb))
    return out


def free_windows(
    record: Record, cfg: ShmConfig, sensors: list[str] | None = None
) -> list[tuple[int, int]]:
    """Index ranges of free vibration: after each vehicle pass, from when the level has fallen to ``free_drop``
    of the pass's peak, for up to ``free_max_s``, stopping before the next pass or when the level sinks to
    ``free_floor_ratio`` x the background. A vehicle on the deck drives the response with its own weight, lane
    and speed; once it has left, the deck rings at its own frequencies, so these windows describe the structure
    alone."""
    sensors = sensors or record.names("acceleration")
    x = record.block(sensors)
    x = x[:, np.isfinite(x).all(axis=0) & (np.nanstd(x, axis=0) > 0)]
    if x.shape[1] == 0:
        return []
    x = x - x.mean(axis=0)
    w = max(1, int(cfg.envelope_s * record.fs))
    m = x.shape[0] // w
    env = np.sqrt((x[: m * w].reshape(m, w, -1) ** 2).mean(axis=(1, 2)))
    floor = float(np.percentile(env, 10))
    if floor <= 0:
        return []
    peaks, _ = find_peaks(
        env,
        height=cfg.pass_min_ratio * floor,
        distance=max(1, int(cfg.pass_min_gap_s / cfg.envelope_s)),
    )
    out: list[tuple[int, int]] = []
    for n, p in enumerate(peaks):
        nxt = int(peaks[n + 1]) if n + 1 < len(peaks) else m
        after = np.flatnonzero(env[p:nxt] <= cfg.free_drop * env[p])
        if len(after) == 0:
            continue
        s = p + int(after[0]) + 1  # the window after the one where the level first fell
        e = min(s + int(cfg.free_max_s / cfg.envelope_s), nxt - int(1.0 / cfg.envelope_s))
        quiet = np.flatnonzero(env[s:e] < cfg.free_floor_ratio * floor)
        if len(quiet):
            e = s + int(quiet[0])
        if (e - s) * cfg.envelope_s >= cfg.free_min_s:
            out.append((s * w, e * w))
    return out


def free_vibration_table(
    records: list[Record], cfg: ShmConfig, reference: str | None = None, neighbours: bool = True
) -> pd.DataFrame:
    """One row per free-vibration window (several per record), with the features of ``vibration_table``."""
    rows: list[dict[str, Any]] = []
    for r in records:
        faults = sensor_faults(r, r.names("acceleration"), cfg)
        for k, (s, e) in enumerate(free_windows(r, cfg)):
            part = Record(
                f"{r.record_id}#{k}",
                r.start + pd.Timedelta(seconds=s / r.fs),
                r.fs,
                r.channels,
                r.data[s:e],
                r.state,
                r.meta,
            )
            sub = ShmConfig(**{**cfg.__dict__, "psd_window_s": (e - s) / r.fs})
            feats = vibration_features(part, sub, reference=reference)
            if neighbours:
                feats.update(neighbour_ratios(part, sub))
            rows.append(
                {
                    "record_id": r.record_id,
                    "event": k,
                    "time": part.start,
                    "duration_s": (e - s) / r.fs,
                    "state": r.state,
                    "faults": "; ".join(f"{a}: {b}" for a, b in faults.items()),
                    **feats,
                }
            )
    return pd.DataFrame(rows)


def vibration_table(
    records: list[Record], cfg: ShmConfig, reference: str | None = None, neighbours: bool = True
) -> pd.DataFrame:
    """One row per record. The reference sensor is fixed across records so shapes compare: given, or the sensor
    that moves most at the resonance of the first record."""
    rows = []
    if reference is None and records:
        first = vibration_features(records[0], cfg)
        shapes = {k.split("|", 1)[1]: abs(v) for k, v in first.items() if k.startswith("shape|")}
        reference = max(shapes, key=shapes.__getitem__) if shapes else None
    for r in records:
        feats = vibration_features(r, cfg, reference=reference)
        if neighbours:
            feats.update(neighbour_ratios(r, cfg))
        faults = sensor_faults(r, r.names("acceleration"), cfg)
        rows.append(
            {
                "record_id": r.record_id,
                "event": 0,
                "time": r.start,
                "state": r.state,
                "faults": "; ".join(f"{k}: {v}" for k, v in faults.items()),
                **feats,
            }
        )
    return pd.DataFrame(rows)
