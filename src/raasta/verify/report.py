"""Writing a verification to disk: a CSV for the spreadsheet and a JSON for the API and the web app."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from raasta.verify.check import Verification

CSV_NAME = "work_verification.csv"
JSON_NAME = "work_verification.json"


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


def records(table: pd.DataFrame) -> list[dict[str, Any]]:
    return [_plain(r) for r in table.to_dict("records")]


def write_report(result: Verification, out_dir: Path) -> tuple[Path, Path]:
    """Write ``work_verification.csv`` (image lists joined by ``;``) and ``work_verification.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = result.table.copy()
    for col in ("evidence_image_ids", "baseline_image_ids"):
        csv[col] = csv[col].map(
            lambda ids: ";".join(map(str, ids)) if isinstance(ids, list) else ""
        )
    csv_path = out_dir / CSV_NAME
    csv.to_csv(csv_path, index=False, encoding="utf-8")
    doc = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "summary": _plain(result.summary),
        "warnings": list(result.warnings),
        "works": records(result.table),
    }
    json_path = out_dir / JSON_NAME
    json_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path
