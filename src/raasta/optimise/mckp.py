"""Exact budget optimiser: a multiple-choice knapsack with exclusions (PLAN §8.10; task D11).

Model (CP-SAT, binary ``x_i`` per candidate work)
* at most one item per ``group_id`` (one pavement treatment per segment);
* ``sum(cost_i * x_i) <= budget``;
* ``x_i + x_j <= 1`` for every pair in ``conflicts_with`` (a renewal makes a marking repaint redundant);
* items whose benefit is below ``min_benefit_cost_ratio * cost`` are not eligible (unless must-do);
* must-do items are forced. A must-do pothole patch is also satisfied by a renewal or strengthening
  on the same segment, which supersede it;
* objective is lexicographic, solved in three exact stages: (1) maximise benefit
  ``pavement + lam * safety``, (2) among those maximise priority (``3 - rating_now``: worse segments
  first, IRC:82 §9.5), (3) among those minimise cost. Money is rounded to whole rupees.

If the must-do items alone exceed the budget the plan contains exactly the cheapest set that
satisfies them, with ``status = "must_do_exceeds_budget"`` and the ``shortfall_inr``.
The solver runs with one worker and a fixed seed, so results are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

#: A must-do patch is also satisfied by these treatments on the same segment.
SUPERSEDES: dict[str, frozenset[str]] = {
    "POTHOLE_PATCH": frozenset({"RENEWAL_BC_30_40", "INVESTIGATE_STRENGTHEN"}),
}
PRIORITY_SCALE = 1000
SEED = 20261002


@dataclass
class Plan:
    budget_inr: int
    lam: float
    status: str  # optimal | feasible | must_do_exceeds_budget | infeasible
    selected: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    shortfall_inr: int = 0
    totals: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Prep:
    ids: list[str]
    cost: np.ndarray
    value: np.ndarray
    priority: np.ndarray
    groups: dict[str, list[int]]
    conflicts: list[tuple[int, int]]
    must: list[int]
    supersedes: dict[int, list[int]]
    ineligible: list[int]


def _prep(items: pd.DataFrame, lam: float, enforce_must_do: bool, min_bcr: float) -> _Prep:
    df = items.reset_index(drop=True)
    ids = df["iv_id"].tolist()
    index = {iv: i for i, iv in enumerate(ids)}
    cost = np.rint(df["cost_inr"].to_numpy(dtype=float)).astype(np.int64)
    value = np.rint(
        df["benefit_pav_inr"].to_numpy(dtype=float)
        + lam * df["benefit_safety_inr"].to_numpy(dtype=float)
    ).astype(np.int64)
    rating = df["rating_now"].to_numpy(dtype=float)
    priority = np.where(
        np.isnan(rating), 0, np.rint((3.0 - np.nan_to_num(rating)) * PRIORITY_SCALE)
    ).astype(np.int64)
    groups: dict[str, list[int]] = {}
    for i, g in enumerate(df["group_id"]):
        if pd.notna(g):
            groups.setdefault(str(g), []).append(i)
    conflicts = sorted(
        {
            tuple(sorted((i, index[j])))
            for i, lst in enumerate(df["conflicts_with"])
            for j in lst
            if j in index
        }
    )  # type: ignore[misc]
    must = [i for i, m in enumerate(df["must_do"]) if bool(m)] if enforce_must_do else []
    codes = df["treatment_code"].tolist()
    supersedes: dict[int, list[int]] = {}
    for i in must:
        if codes[i] in SUPERSEDES and pd.notna(df["group_id"].iloc[i]):
            supersedes[i] = [
                j for j in groups[str(df["group_id"].iloc[i])] if codes[j] in SUPERSEDES[codes[i]]
            ]
    forced = set(must)
    ineligible = [i for i in range(len(ids)) if i not in forced and value[i] < min_bcr * cost[i]]
    return _Prep(ids, cost, value, priority, groups, conflicts, must, supersedes, ineligible)


def _model(p: _Prep, budget: int | None) -> tuple[cp_model.CpModel, list[Any]]:
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(len(p.ids))]
    for members in p.groups.values():
        if len(members) > 1:
            m.AddAtMostOne([x[i] for i in members])
    for i, j in p.conflicts:
        m.AddBoolOr([x[i].Not(), x[j].Not()])
    for i in p.must:
        m.AddBoolOr([x[i], *[x[j] for j in p.supersedes.get(i, [])]])
    for i in p.ineligible:
        m.Add(x[i] == 0)
    if budget is not None:
        m.Add(sum(int(p.cost[i]) * x[i] for i in range(len(x))) <= budget)
    return m, x


def _solve(m: cp_model.CpModel, time_limit_s: float) -> tuple[cp_model.CpSolver, int]:
    s = cp_model.CpSolver()
    s.parameters.num_workers = 1
    s.parameters.random_seed = SEED
    s.parameters.max_time_in_seconds = time_limit_s
    return s, s.Solve(m)


def solve(
    items: pd.DataFrame,
    budget_inr: int,
    *,
    lam: float = 1.0,
    enforce_must_do: bool = True,
    min_benefit_cost_ratio: float = 0.0,
    time_limit_s: float = 5.0,
    segment_lengths: dict[str, float] | None = None,
) -> Plan:
    """Choose the works that maximise benefit within ``budget_inr`` (see the module docstring)."""
    budget = int(budget_inr)
    if budget < 0:
        raise ValueError("budget must be >= 0")
    plan = Plan(budget, lam, "optimal")
    if items.empty:
        plan.totals = _totals(items, [], budget, lam, segment_lengths)
        return plan
    p = _prep(items, lam, enforce_must_do, min_benefit_cost_ratio)

    m, x = _model(p, budget)
    solver, status = _solve(m, time_limit_s)
    if status in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID, cp_model.UNKNOWN):
        # the must-do items do not fit: take the cheapest set that satisfies them
        m0, x0 = _model(p, None)
        m0.Minimize(sum(int(p.cost[i]) * x0[i] for i in range(len(x0))))
        s0, st0 = _solve(m0, time_limit_s)
        if st0 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            plan.status = "infeasible"
            plan.deferred = list(p.ids)
            plan.totals = _totals(items, [], budget, lam, segment_lengths)
            return plan
        chosen = [i for i in range(len(x0)) if s0.Value(x0[i])]
        plan.status = "must_do_exceeds_budget"
        plan.shortfall_inr = int(sum(p.cost[i] for i in chosen)) - budget
    else:
        exact = True
        chosen = []
        stages = (("max", p.value), ("max", p.priority), ("min", p.cost))
        for k, (sense, coef) in enumerate(stages):
            expr = sum(int(coef[i]) * x[i] for i in range(len(x)))
            if sense == "max":
                m.Maximize(expr)
            else:
                m.Minimize(expr)
            solver, st = _solve(m, time_limit_s)
            exact = exact and st == cp_model.OPTIMAL
            if k < len(stages) - 1:  # keep the optimum of this stage as a constraint for the next
                best = round(solver.ObjectiveValue())
                m.Add(expr >= best) if sense == "max" else m.Add(expr <= best)
            else:
                chosen = [i for i in range(len(x)) if solver.Value(x[i])]
        plan.status = "optimal" if exact else "feasible"

    plan.selected = [p.ids[i] for i in chosen]
    plan.deferred = [iv for k, iv in enumerate(p.ids) if k not in set(chosen)]
    plan.totals = _totals(items, plan.selected, budget, lam, segment_lengths)
    return plan


def _totals(
    items: pd.DataFrame,
    selected: list[str],
    budget: int,
    lam: float,
    lengths: dict[str, float] | None,
) -> dict[str, Any]:
    sel = items[items["iv_id"].isin(selected)] if len(items) else items
    z = {
        "benefit_pav": 0.0,
        "benefit_pav_lo": 0.0,
        "benefit_pav_hi": 0.0,
        "benefit_safety": 0.0,
        "benefit_safety_lo": 0.0,
        "benefit_safety_hi": 0.0,
    }
    if len(sel):
        z = {
            "benefit_pav": float(sel["benefit_pav_inr"].sum()),
            "benefit_pav_lo": float(sel["benefit_pav_lo"].sum()),
            "benefit_pav_hi": float(sel["benefit_pav_hi"].sum()),
            "benefit_safety": float(sel["benefit_safety_inr"].sum()),
            "benefit_safety_lo": float(sel["benefit_safety_lo"].sum()),
            "benefit_safety_hi": float(sel["benefit_safety_hi"].sum()),
        }
    seg_items = (
        sel[(sel["group_id"].notna()) & (sel["treatment_code"] != "POTHOLE_PATCH")]
        if len(sel)
        else sel
    )
    seg_ids = set(seg_items["target_id"]) if len(seg_items) else set()
    length_m = sum((lengths or {}).get(s, 100.0) for s in seg_ids)
    cost = float(sel["cost_inr"].sum()) if len(sel) else 0.0
    return {
        "budget_inr": budget,
        "cost_inr": cost,
        "unspent_inr": budget - cost,
        "n_selected": len(sel),
        "km_treated": length_m / 1000.0,
        "assets_fixed": int(sel["target_type"].eq("finding").sum()) if len(sel) else 0,
        "potholes_patched": int(sel["treatment_code"].eq("POTHOLE_PATCH").sum()) if len(sel) else 0,
        "benefit_inr": z["benefit_pav"] + lam * z["benefit_safety"],
        "benefit_lo_inr": z["benefit_pav_lo"] + lam * z["benefit_safety_lo"],
        "benefit_hi_inr": z["benefit_pav_hi"] + lam * z["benefit_safety_hi"],
        **{k: v for k, v in z.items() if not k.endswith(("_lo", "_hi"))},
    }
