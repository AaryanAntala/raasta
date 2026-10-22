"""Monitoring data in one shape, whatever the bridge or the logger.

A ``Record`` is one stretch of samples at one rate (a bridge opening, a vehicle pass, an hour of ambient
vibration) with named channels. Each ``Channel`` says what it measures, in which unit and where, so the
features and the alarm text can name the member a change comes from. Readers for particular datasets live in
``raasta.shm.readers``; anything else only needs to build ``Record`` objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

Kind = Literal["strain", "acceleration", "angle", "temperature", "displacement", "other"]


@dataclass(frozen=True)
class Channel:
    name: str  # "SG10", "A05"
    kind: Kind
    unit: str  # "µm/m", "m/s2", "deg", "°C"
    location: str = ""  # plain description: "counterweight truss, bottom flange"
    #: metres in the bridge's own axes, when known
    position: tuple[float, float, float] | None = None
    axis: str = ""  # measuring direction of a multi-axis sensor ("y" sideways, "z" vertical)


@dataclass
class Record:
    """Samples ``data[i, j]`` of channel ``channels[j]`` at time ``start + i / fs``."""

    record_id: str
    start: pd.Timestamp
    fs: float
    channels: list[Channel]
    #: shape (n_samples, n_channels); NaN where a sample is missing or a sensor faulted
    data: np.ndarray
    #: what is known about the structure's state (for evaluation only; the monitor never reads it)
    state: str | None = None
    meta: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.data.ndim != 2 or self.data.shape[1] != len(self.channels):
            raise ValueError(
                f"{self.record_id}: data has shape {self.data.shape} for {len(self.channels)} channels"
            )
        if self.fs <= 0:
            raise ValueError(f"{self.record_id}: sampling rate must be positive")
        names = [c.name for c in self.channels]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.record_id}: repeated channel names")

    @property
    def n(self) -> int:
        return int(self.data.shape[0])

    @property
    def duration_s(self) -> float:
        return self.n / self.fs

    def names(self, kind: Kind | None = None) -> list[str]:
        return [c.name for c in self.channels if kind is None or c.kind == kind]

    def channel(self, name: str) -> Channel:
        for c in self.channels:
            if c.name == name:
                return c
        raise KeyError(f"{self.record_id}: no channel {name!r}")

    def series(self, name: str) -> np.ndarray:
        return self.data[:, [c.name for c in self.channels].index(name)]

    def block(self, names: list[str]) -> np.ndarray:
        idx = [[c.name for c in self.channels].index(n) for n in names]
        return self.data[:, idx]
