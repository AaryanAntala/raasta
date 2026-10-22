"""Write the web app's data for the three feature pages from the demo outputs.

    uv run python demo/export_web.py      # after demo/run_demo.py

Writes ``web/public/features/{verification,monitoring,tunnel}.json`` and the annotated tunnel photos next to them.
The pages read these static files, so they work wherever the web app is served, with no API route.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"
WEB = HERE.parent / "web" / "public" / "features"


def _clean(v: Any) -> Any:
    """JSON-safe: NaN to None, numpy scalars to Python, rounded floats."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_clean(x) for x in v]
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 3)
    return v


def _records(df: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
    keep = [c for c in cols if c in df.columns]
    return [_clean(r) for r in df[keep].to_dict("records")]


def verification(summary: dict[str, Any]) -> dict[str, Any]:
    w = summary["works_verification"]
    out = OUTPUTS / "works_verification"
    claims = pd.read_csv(out / "simulated_claims.csv", dtype={"work_id": str})
    verdicts = pd.read_csv(out / "simulated_verdicts.csv", dtype={"work_id": str})
    sim = verdicts.merge(claims[["work_id", "answer"]], on="work_id", how="left")
    real = pd.read_csv(
        out / "nh48_aug2025__mar2026" / "work_verification.csv", dtype={"work_id": str}
    )
    cols = ["work_id", "treatment_code", "description", "side", "sign_type", "ch_from_m", "ch_to_m", "claimed_qty",
            "unit", "verdict", "reason", "measured_qty", "baseline_qty", "coverage", "amount_inr"]  # fmt: skip
    return {
        "simulated": {"draws": w["simulated"], "works": _records(sim, [*cols, "answer"])},
        "nothing_done": w["nothing_done"],
        "real_pair": {
            "before": "NH-48, August 2025 (GoPro, 24.9 km)",
            "after": "NH-48, March 2026 (dashcam video, partly another stretch)",
            "by_verdict": w["real_pair"]["by_verdict"],
            "warnings": w["real_pair"]["warnings"],
            "works": _records(real, cols),
        },
    }


def monitoring(summary: dict[str, Any]) -> dict[str, Any]:
    b = summary["bridge_monitoring"]
    out = OUTPUTS / "bridge_monitoring"
    res = {}
    for name in ("vanersborg", "route345"):
        ev = pd.read_csv(out / f"{name}_events.csv")
        rep = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        res[name] = {
            "events": _records(
                ev,
                [
                    "record_id",
                    "event",
                    "time",
                    "state",
                    "baseline",
                    "score",
                    "unusual",
                    "alarm",
                    "top_sensors",
                    "max_angle_deg",
                    "temperature",
                    "faults",
                ],
            ),
            "threshold": _clean(rep["threshold"]),
            "alarms": _clean(rep["alarms"]),
            "sensor_faults": _clean(rep["sensor_faults"]),
            "sensors_set_aside": _clean(rep["sensors_set_aside"]),
            "summary": _clean(b[name]),
        }
    return res


def tunnel(summary: dict[str, Any]) -> dict[str, Any]:
    t = summary["tunnel_lighting"]
    pics = []
    WEB.mkdir(parents=True, exist_ok=True)
    for p in sorted((OUTPUTS / "tunnel_lighting").glob("*.jpg")):
        shutil.copy(p, WEB / p.name)
        kind = "drive" if p.name.startswith("drive_row") else "lamps"
        pics.append({"file": f"/features/{p.name}", "kind": kind})
    return {**_clean(t), "pictures": pics}


def main() -> int:
    summary = json.loads((OUTPUTS / "summary.json").read_text(encoding="utf-8"))
    WEB.mkdir(parents=True, exist_ok=True)
    for name, data in (("verification", verification(summary)), ("monitoring", monitoring(summary)),
                       ("tunnel", tunnel(summary))):  # fmt: skip
        (WEB / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {WEB / name}.json ({(WEB / f'{name}.json').stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
