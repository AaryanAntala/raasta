"""Structural health monitoring of bridges from sensor data (strain, acceleration, inclination, temperature).

A self-contained module: it reads monitoring records (``records``; readers for the two public CC BY 4.0 test
datasets in ``readers``), turns each event into features that describe how the bridge carries a known load
(``features``), learns normal behaviour from a healthy period and flags departures that the healthy period's own
patterns do not explain (``monitor``), and reports alarms with the sensors involved and sensor faults apart from
them. It changes nothing in the road pipeline. Results and limits: ``docs/bridge_monitoring.md``.

    python -m raasta.shm vanersborg --folder data/raw/shm/vanersborg/csv
"""

from raasta.shm.config import ShmConfig
from raasta.shm.features import (
    opening_signatures,
    sensor_faults,
    vibration_features,
    vibration_table,
)
from raasta.shm.monitor import Assessment, assess
from raasta.shm.records import Channel, Record

__all__ = [
    "Assessment",
    "Channel",
    "Record",
    "ShmConfig",
    "assess",
    "opening_signatures",
    "sensor_faults",
    "vibration_features",
    "vibration_table",
]
