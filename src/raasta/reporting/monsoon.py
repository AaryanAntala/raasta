"""Pre-monsoon readiness (PLAN §8.14 F15; task D12).

Which segments are exposed going into the next monsoon: a drain that is blocked or missing on a
segment that is already weak (rating at or below 2.0) or likely to get there (probability of reaching
2.0 by the end of the monsoon at least ``forecast.hotspot_p``). Drains the imagery cannot see are
``not_visible``: they are neither counted as blocked nor as fine, and the summary states how many
kilometres were actually assessed.

Scenario semantics (ADR-010): the ``pre_monsoon`` plan uses the months to the end of the next monsoon
as its benefit horizon, flags clearing blocked drains as must-do (``forecast.monsoon``) and reports
the month by which works must be complete (monsoon onset minus the works lead time). Works are
simulated as taking effect immediately; delivery lead time within the interval is not simulated.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from raasta.core.config import Config
from raasta.core.contracts import columns
from raasta.forecast.horizons import monsoon_horizons

BAD_DRAINS = ("drain_blocked", "no_drain_visible")


def monsoon_timing(as_of: date, cfg: Config) -> dict[str, int]:
    """Months to the monsoon onset and end, and the month by which works must be complete."""
    m = cfg.forecast.monsoon
    onset, end = monsoon_horizons(as_of, m.onset_month, m.end_month)
    return {
        "months_to_onset": onset,
        "months_to_end": end,
        "works_complete_by_month": max(0, onset - m.works_lead_months),
    }


def build_monsoon_readiness(
    forecast: pd.DataFrame, distress: pd.DataFrame, drainage: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    """One row per segment: chance of rating <= 2.0 at monsoon end, drain states and hotspot flag."""
    hot_p = cfg.forecast.hotspot_p
    keep = cfg.irc82.preventive_before_rating.value
    p_end = (
        forecast[forecast["horizon_label"] == "monsoon_end"].set_index("segment_id")["p_below_2"]
        if len(forecast)
        else pd.Series(dtype=float)
    )
    drain = (
        drainage.set_index(["segment_id", "side"])["state"]
        if len(drainage)
        else pd.Series(dtype=object)
    )
    rows: list[dict[str, Any]] = []
    for r in distress.itertuples(index=False):
        sid = r.segment_id
        left = str(drain.get((sid, "L"), "not_visible"))
        right = str(drain.get((sid, "R"), "not_visible"))
        assessable = pd.notna(r.rating_irc_norm)
        p = float(p_end[sid]) if sid in p_end.index else None
        weak = assessable and (
            round(float(r.rating_irc_norm), 1) <= keep or (p is not None and p >= hot_p)
        )
        bad_drain = left in BAD_DRAINS or right in BAD_DRAINS
        rows.append(
            {
                "segment_id": sid,
                "p_below_2_monsoon_end": p,
                "drain_state_left": left,
                "drain_state_right": right,
                "hotspot": bool(weak and bad_drain),
            }
        )
    return pd.DataFrame(rows, columns=[c.name for c in columns("monsoon_readiness")])


def monsoon_summary(
    readiness: pd.DataFrame,
    interventions_monsoon: pd.DataFrame,
    segment_lengths: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Headline numbers for the readiness card."""
    length = lambda sid: (segment_lengths or {}).get(sid, 100.0)  # noqa: E731
    visible = readiness[
        (readiness["drain_state_left"] != "not_visible")
        | (readiness["drain_state_right"] != "not_visible")
    ]
    blocked = readiness[
        (readiness["drain_state_left"] == "drain_blocked")
        | (readiness["drain_state_right"] == "drain_blocked")
    ]
    drains = (
        interventions_monsoon[interventions_monsoon["treatment_code"] == "DRAIN_CLEAR"]
        if len(interventions_monsoon)
        else interventions_monsoon
    )
    return {
        "assessed_km": sum(length(s) for s in visible["segment_id"]) / 1000.0,
        "km_with_blocked_or_missing_drains": sum(
            length(r.segment_id)
            for r in readiness.itertuples()
            if r.drain_state_left in BAD_DRAINS or r.drain_state_right in BAD_DRAINS
        )
        / 1000.0,
        "n_segments_with_blocked_drains": len(blocked),
        "n_hotspots": int(readiness["hotspot"].sum()),
        "cost_to_clear_blocked_drains_inr": float(drains["cost_inr"].sum()) if len(drains) else 0.0,
        "avoided_damage_benefit_inr": float(drains["benefit_pav_inr"].sum())
        if len(drains)
        else 0.0,
    }
