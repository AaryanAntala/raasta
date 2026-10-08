"""Pavement-distress findings (stage S13): what is wrong with the road surface, not only which assets are absent.

One finding per assessable 100 m segment whose measured cracking reaches the reporting floor, and one per pothole.
Severity comes from the IRC:82-2015 Table 5.1 bands in ``configs/irc82.yaml``: a parameter in the Poor band is critical,
Fair is major; cracking below Fair is advisory, and a pothole in a segment still under the Poor band is major (our policy).
Distress seen in a segment the system could not rate (too little imagery) is not turned into a finding about that segment,
except potholes, which are hazards wherever they are seen.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from raasta.core.config import Config

CRACK_CLASSES = ("alligator_crack", "longitudinal_crack", "transverse_crack")
CITATION = "IRC:82-2015 Table 5.1 (Highways): cracking under 5 % Good, 5 to 10 % Fair, over 10 % Poor; potholes under 0.1 % Good, over 1 % Poor"


def _band(pct: float, good_below: float, poor_above: float) -> str:
    return "poor" if pct > poor_above else "fair" if pct >= good_below else "good"


def _names(counts: pd.Series) -> str:
    parts = [f"{n} {c.replace('_', ' ')}{'s' if n != 1 else ''}" for c, n in counts.items()]
    return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]


def distress_findings(
    obs: pd.DataFrame,
    distress: pd.DataFrame,
    segments: pd.DataFrame,
    cfg: Config,
    blind: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Finding rows (without ``finding_id``) in the ``findings`` contract. Classes the detectors cannot see on this
    imagery (``blind``, for example every damage class on a night drive) never become findings."""
    hw = cfg.irc82.highway
    floor = cfg.irc82.distress_findings.cracking_report_from_pct.value
    seg = segments.reset_index(drop=True)
    dist = distress.set_index("segment_id")
    d = obs[(obs["kind"] == "distress") & ~obs["class_name"].isin(blind)]
    where = np.clip(
        np.searchsorted(seg["ch_start_m"].to_numpy(), np.round(d["chainage_m"].to_numpy(), 3), side="right") - 1,
        0, max(len(seg) - 1, 0),
    )  # fmt: skip
    d = d.assign(segment_id=seg["segment_id"].to_numpy()[where] if len(seg) else [])
    rows: list[dict[str, Any]] = []

    for s in seg.itertuples(index=False):
        if not s.assessable or s.segment_id not in dist.index:
            continue
        r = dist.loc[s.segment_id]
        pct = r["cracking_pct"]
        if pd.isna(pct) or pct < floor:
            continue
        band = _band(pct, hw["cracking"].good_below.value, hw["cracking"].poor_above.value)
        here = d[(d["segment_id"] == s.segment_id) & d["class_name"].isin(CRACK_CLASSES)]
        if here.empty:
            continue
        unmeasured = int(here["extent_m2"].isna().sum())
        top = here.sort_values("extent_m2", ascending=False, na_position="last")
        rating = f" The segment is rated {r['band']} overall." if pd.notna(r["band"]) else ""
        rows.append({
            "req_id": None, "obs_id": str(top.iloc[0]["obs_id"]), "rule_id": f"CRACKING_{band.upper()}",
            "asset_type": "pavement", "finding_type": "distress",
            "criticality": {"poor": "critical", "fair": "major", "good": "advisory"}[band],
            "chainage_m": float((s.ch_start_m + s.ch_end_m) / 2.0),
            "evidence_image_ids": list(dict.fromkeys(top["best_image_id"].astype(str)))[:4],
            "matched_obs_id": None, "confidence": float(here["mean_score"].mean()),
            "citation": CITATION, "rule_status": "verified" if band != "good" else "provisional",
            "detail": (
                f"Cracking over {pct:.1f}% of the surveyed surface in this 100 m ({_names(here['class_name'].value_counts())} found)."
                f"{rating}"
                + (f" {unmeasured} of the cracks were too far away to measure and are not in the percentage." if unmeasured else "")
            ),
        })  # fmt: skip

    for o in d[d["class_name"] == "pothole"].itertuples(index=False):
        pct = dist["potholes_pct"].get(o.segment_id, np.nan)
        poor = bool(pd.notna(pct) and pct > hw["potholes"].poor_above.value)
        size = (
            f"about {o.extent_m2:.2f} m² (range {o.extent_lo_m2:.2f} to {o.extent_hi_m2:.2f})"
            if pd.notna(o.extent_m2) else "size not measurable from the photos"
        )  # fmt: skip
        rows.append({
            "req_id": None, "obs_id": str(o.obs_id), "rule_id": "POTHOLE_POOR" if poor else "POTHOLE_SEEN",
            "asset_type": "pavement", "finding_type": "distress", "criticality": "critical" if poor else "major",
            "chainage_m": float(o.chainage_m), "evidence_image_ids": [str(o.best_image_id)],
            "matched_obs_id": None, "confidence": float(o.mean_score), "citation": CITATION,
            "rule_status": "verified" if poor else "provisional",
            "detail": f"Pothole, {size}. Seen in {int(o.n_views)} photo{'s' if o.n_views != 1 else ''}."
            + (f" Potholes cover {pct:.2f}% of this segment, over the 1% that rates it Poor." if poor else ""),
        })  # fmt: skip
    return rows
