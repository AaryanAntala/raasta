"""Km-section scorecard: one row per block of road (5 km by default) with what an engineer needs to decide where to go first.

Each row counts the 100 m stretches by IRC:82 band, the road-surface findings (cracking, potholes) and the asset findings
(missing or bad signs, barriers, markings) by criticality, and the cost of the candidate works that start in the block.
Rows are ranked worst first: critical findings, then major, then the lower mean rating. Contractor packages are not in the
data, so the blocks are plain length sections; map a block to a package by its chainage range.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from raasta.db.repo import FileRepo

LEVELS = ("critical", "major", "advisory")


def sections(repo: FileRepo, block_m: float = 5000.0) -> list[dict[str, Any]]:
    seg = repo.segment_table()
    f = pd.DataFrame(repo.findings())
    iv = repo.intervention_table()
    seg = seg.assign(block=(seg["ch_start_m"] // block_m).astype(int))
    if len(f):
        f = f[f["finding_type"].isin(["missing", "damaged", "faded", "obscured", "distress"])]
        f = f.assign(block=(f["chainage_m"] // block_m).astype(int))
    iv = iv.assign(block=(iv["ch_from_m"] // block_m).astype(int))
    end = float(seg["ch_end_m"].max())
    rows: list[dict[str, Any]] = []
    for b, s in seg.groupby("block"):
        rated = s[s["assessable"] & s["rating_irc_norm"].notna()]
        row: dict[str, Any] = {
            "ch_start_m": float(b * block_m), "ch_end_m": float(min((b + 1) * block_m, end)),
            "stretches": len(s), "rated": len(rated),
            "mean_rating": float(rated["rating_irc_norm"].mean()) if len(rated) else None,
            "poor": int((rated["band"] == "Poor").sum()), "fair": int((rated["band"] == "Fair").sum()),
            "good": int((rated["band"] == "Good").sum()),
        }  # fmt: skip
        fb = f[f["block"] == b] if len(f) else f
        for name, mask in (
            (
                ("surface", fb["finding_type"] == "distress"),
                ("assets", fb["finding_type"] != "distress"),
            )
            if len(fb)
            else ()
        ):
            for lv in LEVELS:
                row[f"{name}_{lv}"] = int((mask & (fb["criticality"] == lv)).sum())
        for name in ("surface", "assets"):
            for lv in LEVELS:
                row.setdefault(f"{name}_{lv}", 0)
        ib = iv[iv["block"] == b]
        row["works"] = len(ib)
        row["works_cost_inr"] = float(ib["cost_inr"].sum())
        rows.append(row)
    rows.sort(key=lambda r: (-(r["surface_critical"] + r["assets_critical"]), -(r["surface_major"] + r["assets_major"]),
                             r["mean_rating"] if r["mean_rating"] is not None else 9.0))  # fmt: skip
    for k, r in enumerate(rows, 1):
        r["rank"] = k
    return rows
