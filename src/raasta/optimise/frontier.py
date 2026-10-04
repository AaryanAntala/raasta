"""Benefit versus budget curve (PLAN §8.10)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from raasta.core.contracts import columns
from raasta.optimise.mckp import solve

#: Budget large enough to remove the budget constraint.
UNLIMITED = 10**15


def unlimited_cost(
    items: pd.DataFrame, lam: float, time_limit_s: float, min_bcr: float = 0.0
) -> int:
    """Cost of the best plan with no budget limit (the top of the frontier)."""
    plan = solve(
        items, UNLIMITED, lam=lam, min_benefit_cost_ratio=min_bcr, time_limit_s=time_limit_s
    )
    return round(plan.totals["cost_inr"])


def budget_grid(top: int, points: int) -> list[int]:
    """``points`` budgets from 0 to ``top``, denser at the low end where cheap works dominate."""
    t = np.linspace(0.0, 1.0, points) ** 2
    return sorted({round(top * v) for v in t})


def frontier(
    items: pd.DataFrame,
    scenario: str,
    lam: float,
    points: int,
    time_limit_s: float,
    segment_lengths: dict[str, float] | None = None,
    min_bcr: float = 0.0,
) -> pd.DataFrame:
    """One row per budget level with the benefit (and its bounds) of the optimal plan."""
    top = unlimited_cost(items, lam, time_limit_s, min_bcr)
    rows = []
    for b in budget_grid(top, points):
        plan = solve(
            items,
            b,
            lam=lam,
            min_benefit_cost_ratio=min_bcr,
            time_limit_s=time_limit_s,
            segment_lengths=segment_lengths,
        )
        t = plan.totals
        rows.append(
            {
                "scenario": scenario,
                "budget_inr": float(b),
                "cost_inr": float(t["cost_inr"]),
                "benefit_p50": float(t["benefit_inr"]),
                "benefit_lo": float(t["benefit_lo_inr"]),
                "benefit_hi": float(t["benefit_hi_inr"]),
                "n_selected": int(t["n_selected"]),
            }
        )
    return pd.DataFrame(rows, columns=[c.name for c in columns("frontier")])
