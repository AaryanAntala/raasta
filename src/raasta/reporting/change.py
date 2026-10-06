"""Change between two surveys of the same road (PLAN F12).

Segments are paired by position (nearest centre within ``MAX_GAP_M``, each later segment to one earlier one). A
change in a quantity is reported only when the two surveys' uncertainty ranges do not overlap, so noise between
cameras, seasons and detector thresholds is not shown as deterioration. Asset findings are paired within
``ASSET_GAP_M`` and only in the stretch the later survey covered. The two surveys use different cameras and may
differ in season: this is a screening view, not a measurement of deterioration.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

MAX_GAP_M = 60.0
ASSET_GAP_M = 40.0
M_PER_DEG = 111_000.0
QUANTITIES = ("cracking", "potholes")
ASSET_TYPES = ("missing", "damaged", "faded", "obscured")


def _centres(feats: list[dict[str, Any]]) -> np.ndarray:
    out = []
    for f in feats:
        c = np.array(f["geometry"]["coordinates"], dtype=float)
        while c.ndim > 2:
            c = c[0]
        out.append(c.mean(0))
    return np.array(out)


def _xy(lonlat: np.ndarray) -> np.ndarray:
    lat0 = float(np.mean(lonlat[:, 1])) if len(lonlat) else 0.0
    return lonlat * np.array([M_PER_DEG * np.cos(np.radians(lat0)), M_PER_DEG])


def _range_change(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> str:
    if any(pd.isna(v) for v in (a_lo, a_hi, b_lo, b_hi)):
        return "not_comparable"
    if b_lo > a_hi:
        return "worse"
    if b_hi < a_lo:
        return "better"
    return "no_clear_change"


def compare(earlier: Any, later: Any) -> dict[str, Any]:
    """Change from ``earlier`` to ``later`` (two ``FileRepo``s of the same road, same direction of travel)."""
    ea, la = earlier.segment_table(), later.segment_table()
    gj_e, gj_l = earlier.segments_geojson()["features"], later.segments_geojson()["features"]
    ce, cl = _centres(gj_e), _centres(gj_l)
    pairs: list[dict[str, Any]] = []
    if len(ce) and len(cl):
        both = _xy(np.vstack([ce, cl]))
        dist, idx = cKDTree(both[: len(ce)]).query(both[len(ce) :])
        for j, (d, i) in enumerate(zip(dist, idx, strict=True)):
            if d > MAX_GAP_M:
                continue
            e, lt = ea.iloc[int(i)], la.iloc[j]
            row: dict[str, Any] = {
                "earlier_segment": str(e["segment_id"]), "later_segment": str(lt["segment_id"]),
                "later_ch_start_m": float(lt["ch_start_m"]), "gap_m": round(float(d), 1),
                "band_earlier": e["band"], "band_later": lt["band"],
                "rating_earlier": _num(e["rating_irc_norm"]), "rating_later": _num(lt["rating_irc_norm"]),
            }  # fmt: skip
            r = _range_change(e["rating_lo"], e["rating_hi"], lt["rating_lo"], lt["rating_hi"])
            row["rating_change"] = {"worse": "better", "better": "worse"}.get(
                r, r
            )  # a higher rating is better
            for q in QUANTITIES:
                row[f"{q}_earlier"] = _num(e[f"{q}_pct"])
                row[f"{q}_later"] = _num(lt[f"{q}_pct"])
                row[f"{q}_change"] = _range_change(
                    e[f"{q}_lo"], e[f"{q}_hi"], lt[f"{q}_lo"], lt[f"{q}_hi"]
                )
            pairs.append(row)
    summary: dict[str, Any] = {"segments_compared": len(pairs)}
    for key in ("rating_change", *(f"{q}_change" for q in QUANTITIES)):
        summary[key] = pd.Series([p[key] for p in pairs], dtype=object).value_counts().to_dict()
    both = [
        p
        for p in pairs
        if p["band_earlier"] is not None
        and p["band_later"] is not None
        and p["band_earlier"] == p["band_earlier"]
        and p["band_later"] == p["band_later"]
    ]
    summary["band_changes"] = sum(1 for p in both if p["band_earlier"] != p["band_later"])
    clear = [p["cracking_change"] for p in pairs if p["cracking_change"] in ("worse", "better")]
    if clear:
        top = max(("worse", "better"), key=clear.count)
        summary["cracking_same_direction_share"] = round(clear.count(top) / len(clear), 2)
        summary["cracking_direction"] = top
        if len(clear) >= 5 and summary["cracking_same_direction_share"] >= 0.8:
            summary["warning"] = (
                f"Nearly all clear changes point the same way ({top}). Two different cameras (and detector response) "
                "can shift every quantity together, so a one-way shift is not evidence of real change."
            )
    return {
        "earlier": {
            "id": earlier.corridor()["id"],
            "captured": earlier.corridor()["imagery"].get("first_capture"),
        },
        "later": {
            "id": later.corridor()["id"],
            "captured": later.corridor()["imagery"].get("first_capture"),
        },
        "summary": summary,
        "segments": pairs,
        "assets": _asset_changes(earlier, later, [p["later_segment"] for p in pairs]),
        "note": "Different cameras and seasons: a change is shown only where the two surveys' ranges do not overlap.",
    }


def _num(v: Any) -> float | None:
    return None if pd.isna(v) else round(float(v), 3)


def _asset_changes(earlier: Any, later: Any, covered: list[str]) -> dict[str, Any]:
    """Missing-asset findings present in both surveys, only in the later one, or only in the earlier one (and only
    where the later survey covered the stretch, otherwise the earlier finding was not re-surveyed)."""
    fe = [f for f in earlier.findings() if f["finding_type"] in ASSET_TYPES]
    fl = [f for f in later.findings() if f["finding_type"] in ASSET_TYPES]
    seg_cover = set(covered)
    xe = _xy(np.array([[f["lon"], f["lat"]] for f in fe + fl]).reshape(-1, 2))
    pe, pl = xe[: len(fe)], xe[len(fe) :]
    near_l = cKDTree(pl) if len(fl) else None
    near_e = cKDTree(pe) if len(fe) else None
    out: dict[str, list[dict[str, Any]]] = {
        "persisting": [],
        "new": [],
        "not_seen_again": [],
        "not_resurveyed": [],
    }
    matched_e: set[int] = set()
    for j, f in enumerate(fl):
        hit = None
        if near_e is not None:
            for i in near_e.query_ball_point(pl[j], ASSET_GAP_M):
                if fe[i]["rule_id"] == f["rule_id"] and fe[i]["asset_type"] == f["asset_type"]:
                    hit = i
                    break
        item = _asset(f)
        if hit is None:
            out["new"].append(item)
        else:
            matched_e.add(hit)
            out["persisting"].append(item)
    for i, f in enumerate(fe):
        if i in matched_e:
            continue
        near_later = near_l.query_ball_point(pe[i], 120.0) if near_l is not None else []
        covered_here = bool(near_later) or (f.get("segment_id") in seg_cover)
        out["not_seen_again" if covered_here else "not_resurveyed"].append(_asset(f))
    return {"counts": {k: len(v) for k, v in out.items()}, **out}


def _asset(f: dict[str, Any]) -> dict[str, Any]:
    return {
        k: f.get(k)
        for k in (
            "finding_id",
            "finding_type",
            "criticality",
            "rule_id",
            "asset_type",
            "chainage_m",
            "lon",
            "lat",
        )
    }
