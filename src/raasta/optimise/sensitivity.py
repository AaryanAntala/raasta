"""Robustness of a plan to the assumptions behind it (PLAN §8.10).

The plan at the base budget is re-solved under alternate assumptions and compared with the base plan:
the Jaccard overlap of the selected sets and the Kendall tau of the benefit-per-rupee ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from raasta.core.config import Config
from raasta.core.contracts import columns
from raasta.optimise.mckp import solve


def _alternates(items: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    v_lo, v_hi = cfg.safety.vsl_multiplier_range
    base_vsl = cfg.safety.vsl_multiplier.value
    out: dict[str, pd.DataFrame] = {}
    for name, factor in (("vsl_low", v_lo / base_vsl), ("vsl_high", v_hi / base_vsl)):
        d = items.copy()
        d["benefit_safety_inr"] = d["benefit_safety_inr"] * factor
        out[name] = d
    for name, suffix in (("benefit_p10", "lo"), ("benefit_p90", "hi")):
        d = items.copy()
        d["benefit_pav_inr"] = d[f"benefit_pav_{suffix}"]
        d["benefit_safety_inr"] = d[f"benefit_safety_{suffix}"]
        out[name] = d
    for name, factor in (("cost_plus_20", 1.2), ("cost_minus_20", 0.8)):
        d = items.copy()
        d["cost_inr"] = d["cost_inr"] * factor
        out[name] = d
    return out


def _ratio(items: pd.DataFrame, lam: float) -> np.ndarray:
    return (
        (items["benefit_pav_inr"] + lam * items["benefit_safety_inr"])
        / items["cost_inr"].clip(lower=1.0)
    ).to_numpy(dtype=float)


def sensitivity(
    items: pd.DataFrame,
    budget_inr: int,
    cfg: Config,
    lam: float,
    time_limit_s: float,
    min_bcr: float = 0.0,
    scenario: str = "standard",
) -> pd.DataFrame:
    base = solve(
        items, budget_inr, lam=lam, min_benefit_cost_ratio=min_bcr, time_limit_s=time_limit_s
    )
    base_set = set(base.selected)
    base_ratio = _ratio(items, lam)
    rows = []
    for name, alt in _alternates(items, cfg).items():
        plan = solve(
            alt, budget_inr, lam=lam, min_benefit_cost_ratio=min_bcr, time_limit_s=time_limit_s
        )
        chosen = set(plan.selected)
        union = base_set | chosen
        jaccard = 1.0 if not union else len(base_set & chosen) / len(union)
        tau = None
        if len(items) >= 3:
            value = kendalltau(base_ratio, _ratio(alt, lam)).statistic
            tau = None if np.isnan(value) else float(value)
        rows.append(
            {
                "scenario": scenario,
                "assumption": name,
                "jaccard": float(jaccard),
                "kendall_tau": tau,
                "n_selected": len(chosen),
            }
        )
    return pd.DataFrame(rows, columns=[c.name for c in columns("sensitivity")])
