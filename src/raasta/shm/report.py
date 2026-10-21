"""Writing an assessment to disk: events as CSV, alarms, sensor faults and metrics as JSON."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from raasta.shm.monitor import Assessment


def _plain(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple | np.ndarray):
        return [_plain(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating | float):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    return v


def write_assessment(
    res: Assessment, out_dir: Path, metrics: dict[str, Any] | None = None, name: str = "monitoring"
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}_events.csv"
    res.events.to_csv(csv_path, index=False, encoding="utf-8")
    doc = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "alarms": _plain(res.alarms),
        "sensor_faults": _plain(res.sensor_faults),
        "sensors_set_aside": _plain(res.set_aside),
        "what_the_monitor_can_see": _plain(res.detectability),
        "corrected_for": _plain(res.adjusted_for),
        "threshold": res.threshold,
        "common_patterns_removed": res.common_modes,
        "common_pattern_share": res.common_mode_share,
        "metrics": _plain(metrics or {}),
    }
    json_path = out_dir / f"{name}.json"
    json_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path
