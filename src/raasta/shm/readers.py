"""Readers for the public monitoring datasets used to test this module. Both are CC BY 4.0.

* Vänersborg Bridge (Sweden), Leander et al., Data in Brief 51:109729 (2023), Zenodo doi:10.5281/zenodo.8300495:
  railway bascule bridge, 64 ten-minute-plus files around bridge openings at 200 Hz, 16 strain gauges, 5
  accelerometers, an inclinometer on the leaf and air temperature. A crack in a counterweight truss member formed
  during the opening in file ``2023_03_09T23_45_25.csv``. Channel layout as given in the article (Table 2).
* Route 345 Bridge over Big Sucker Brook (Waddington, NY, USA), Zenodo doi:10.5281/zenodo.13737790: steel
  multi-stringer road bridge, 30 dual-axis accelerometers at 128 Hz during vehicle passes, two baseline states and
  six imposed damage states. The strain group of that file is byte-for-byte the same in every state (checked on
  the published file), so it carries no information about damage and is not read.

Values a sensor cannot produce (logger fill values, a faulted accelerometer reading 8e15 m/s2 in the fracture
file) become NaN and are counted in ``meta["faulty_samples"]``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from raasta.shm.records import Channel, Kind, Record

#: values beyond these are logger fill values or sensor faults, not measurements
PLAUSIBLE: dict[str, float] = {
    "strain": 1.0e4,  # µm/m
    "acceleration": 1.0e2,  # m/s2
    "angle": 180.0,  # degrees
    "temperature": 80.0,  # °C
    "displacement": 1.0e3,
    "other": 1.0e6,
}


def clean(data: np.ndarray, channels: list[Channel]) -> tuple[np.ndarray, int]:
    out = np.array(data, dtype=float, copy=True)
    bad = 0
    for j, c in enumerate(channels):
        col = out[:, j]
        mask = ~np.isfinite(col) | (np.abs(col) > PLAUSIBLE[c.kind])
        bad += int(mask.sum())
        col[mask] = np.nan
    return out, bad


# --------------------------------------------------------------------------------------------
# Vänersborg
# --------------------------------------------------------------------------------------------
VANERSBORG_FS = 200.0
VANERSBORG_FRACTURE_FILE = "2023_03_09T23_45_25"


def vanersborg_channels() -> list[tuple[str, Channel]]:
    """(CSV column, channel) pairs; unconnected and wind channels are left out."""
    out: list[tuple[str, Channel]] = []
    for i in range(1, 17):
        loc = "counterweight truss" if i in (9, 10) else ""
        out.append((f"ch_{i}", Channel(f"SG{i}", "strain", "µm/m", loc)))
    for i, col in enumerate(range(18, 23), start=1):
        out.append((f"ch_{col}", Channel(f"A{i}", "acceleration", "m/s2")))
    out.append(("ch_25", Channel("Inc", "angle", "deg", "leaf, near the main trunnion")))
    out.append(("ch_30", Channel("Tair", "temperature", "°C", "weather station")))
    return out


def read_vanersborg(path: Path, state: str | None = None) -> Record:
    path = Path(path)
    pairs = vanersborg_channels()
    df = pd.read_csv(path, usecols=["ts", *(col for col, _ in pairs)])
    channels = [c for _, c in pairs]
    data, bad = clean(df[[col for col, _ in pairs]].to_numpy(dtype=float), channels)
    start = pd.Timestamp(df["ts"].iloc[0], tz="UTC")
    return Record(
        record_id=path.stem,
        start=start,
        fs=VANERSBORG_FS,
        channels=channels,
        data=data,
        state=state,
        meta={"source": "Vänersborg Bridge (CC BY 4.0)", "faulty_samples": str(bad)},
    )


def vanersborg_state(stem: str) -> str:
    """Known state of a Vänersborg file, for evaluation: the fracture formed during that file's opening."""
    if stem < VANERSBORG_FRACTURE_FILE:
        return "healthy"
    return "fracture" if stem == VANERSBORG_FRACTURE_FILE else "cracked"


def read_vanersborg_folder(folder: Path) -> list[Record]:
    files = sorted(p for p in Path(folder).glob("*.csv") if re.match(r"\d{4}_\d{2}_\d{2}T", p.stem))
    return [read_vanersborg(p, vanersborg_state(p.stem)) for p in files]


# --------------------------------------------------------------------------------------------
# Route 345
# --------------------------------------------------------------------------------------------
def _text(v: object) -> str:
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return _text(v.ravel()[0]) if v.size else ""
    return str(v)


def read_route345(path: Path, axes: tuple[str, ...] = ("z",)) -> list[Record]:
    """One record per acceleration test (vehicle passes), in the order of the file; ``state`` is the group name
    (baseline_1, damage_3, ...) and ``meta`` carries the damage description."""
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("reading Route 345 needs h5py: uv run --with h5py ...") from exc

    out: list[Record] = []
    with h5py.File(path, "r") as f:
        for state in f:
            g = f[state]
            meta = {k: _text(v) for k, v in g.attrs.items()}
            meta["source"] = "Route 345 Bridge over Big Sucker Brook (CC BY 4.0)"
            for test in g["acceleration"]:
                t = g["acceleration"][test]
                channels: list[Channel] = []
                cols: list[np.ndarray] = []
                fs: float | None = None
                for name in sorted(t):
                    s = t[name]
                    rate = float(np.asarray(s.attrs["sample_rate"]).ravel()[0])
                    if fs is not None and rate != fs:
                        raise ValueError(f"{state}/{test}: mixed sampling rates")
                    fs = rate
                    pos = tuple(float(x) for x in np.asarray(s.attrs["position"]).ravel()[:3])
                    for ax in axes:
                        kind: Kind = "acceleration"
                        channels.append(
                            Channel(
                                name if len(axes) == 1 else f"{name}{ax}",
                                kind,
                                "as recorded",  # the file does not state the unit
                                _text(s.attrs.get("location", "")),
                                (pos[0], pos[1], pos[2]),
                                ax,
                            )
                        )
                        cols.append(np.asarray(s[ax][()], dtype=float).ravel())
                n = min(len(c) for c in cols)
                data, bad = clean(np.column_stack([c[:n] for c in cols]), channels)
                when = _text(t.attrs.get("time", ""))
                out.append(
                    Record(
                        record_id=f"{state}/{test}",
                        start=pd.Timestamp(when, tz="UTC") if when else pd.Timestamp(0, tz="UTC"),
                        fs=float(fs or 0.0),
                        channels=channels,
                        data=data,
                        state=state,
                        meta={**meta, "faulty_samples": str(bad)},
                    )
                )
    return out
