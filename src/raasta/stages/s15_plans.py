"""S15 budget plans, frontier and sensitivity (PLAN §8.10; task D11)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, ClassVar

import pandas as pd

from raasta.core.contracts import columns
from raasta.core.stage import RunContext, Stage
from raasta.forecast.inputs import as_of_date
from raasta.optimise.frontier import frontier, unlimited_cost
from raasta.optimise.mckp import Plan, solve
from raasta.optimise.sensitivity import sensitivity
from raasta.reporting.monsoon import monsoon_timing

SCENARIO = "standard"
CREATED = datetime(2026, 1, 1, tzinfo=UTC)  # fixed so artefacts are reproducible


def plan_json(plan: Plan, items: pd.DataFrame) -> dict[str, Any]:
    """The JSON documents stored for a plan (params, totals, deferred items, cost of waiting)."""
    by_id = items.set_index("iv_id")
    deferred = by_id.loc[plan.deferred] if plan.deferred else by_id.iloc[0:0]
    rows = [
        {
            "iv_id": iv,
            "treatment_code": r["treatment_code"],
            "target_id": r["target_id"],
            "cost_inr": float(r["cost_inr"]),
            "benefit_inr": float(r["benefit_pav_inr"] + plan.lam * r["benefit_safety_inr"]),
            "trigger_month": None if pd.isna(r["trigger_month"]) else int(r["trigger_month"]),
            "delay_cost_3m": float(r["delay_cost_3m"]),
            "delay_cost_6m": float(r["delay_cost_6m"]),
            "delay_cost_12m": float(r["delay_cost_12m"]),
        }
        for iv, r in deferred.iterrows()
    ]
    waiting = {
        f"{m}m": {
            "mean": float(deferred[f"delay_cost_{m}m"].sum()),
            "lo": float(deferred[f"delay_cost_{m}m_lo"].sum()),
            "hi": float(deferred[f"delay_cost_{m}m_hi"].sum()),
        }
        for m in (3, 6, 12)
    }
    return {
        "params": {
            "budget_inr": plan.budget_inr,
            "lam_safety": plan.lam,
            "status": plan.status,
            "shortfall_inr": plan.shortfall_inr,
        },
        "totals": plan.totals,
        "deferred": rows,
        "deferred_cost_of_waiting": waiting,
    }


SCENARIOS = {"standard": "interventions", "pre_monsoon": "interventions_monsoon"}


class Plans(Stage):
    id: ClassVar[str] = "S15"
    name: ClassVar[str] = "plans"
    inputs: ClassVar[tuple[str, ...]] = ("interventions", "interventions_monsoon", "segments")
    outputs: ClassVar[tuple[str, ...]] = ("plans", "frontier", "sensitivity")
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline", "safety", "forecast")
    code_modules: ClassVar[tuple[str, ...]] = (
        "raasta.optimise.mckp",
        "raasta.optimise.frontier",
        "raasta.optimise.sensitivity",
        "raasta.reporting.monsoon",
    )

    def run(self, ctx: RunContext) -> None:
        pc = ctx.cfg.pipeline.planning
        segs = pd.DataFrame(ctx.read("segments"))
        lengths = dict(zip(segs["segment_id"], segs["ch_end_m"] - segs["ch_start_m"], strict=True))
        bcr = pc.min_benefit_cost_ratio
        timing = monsoon_timing(as_of_date(ctx.corridor, ctx.cfg), ctx.cfg)
        plans, fronts, sens = [], [], []
        for scenario, artefact in SCENARIOS.items():
            items = pd.DataFrame(ctx.read(artefact))
            top = unlimited_cost(items, pc.lam_safety, pc.time_limit_s, bcr)
            for frac in pc.stored_budget_fractions:
                budget = round(top * frac)
                plan = solve(
                    items,
                    budget,
                    lam=pc.lam_safety,
                    min_benefit_cost_ratio=bcr,
                    time_limit_s=pc.time_limit_s,
                    segment_lengths=lengths,
                )
                doc = plan_json(plan, items)
                if scenario == "pre_monsoon":
                    doc["params"].update(timing)
                plans.append(
                    {
                        "plan_id": f"plan_{scenario}_{budget}",
                        "budget_inr": float(budget),
                        "scenario": scenario,
                        "params": json.dumps(doc["params"], sort_keys=True),
                        "selected_iv_ids": plan.selected,
                        "totals": json.dumps(doc["totals"], sort_keys=True),
                        "deferred": json.dumps(doc["deferred"]),
                        "deferred_cost_of_waiting": json.dumps(
                            doc["deferred_cost_of_waiting"], sort_keys=True
                        ),
                        "created_at": pd.Timestamp(CREATED),
                    }
                )
            fronts.append(
                frontier(
                    items,
                    scenario,
                    pc.lam_safety,
                    pc.frontier_points,
                    pc.time_limit_s,
                    lengths,
                    bcr,
                )
            )
            sens.append(
                sensitivity(
                    items,
                    round(top * pc.sensitivity_fraction),
                    ctx.cfg,
                    pc.lam_safety,
                    pc.time_limit_s,
                    bcr,
                    scenario,
                )
            )
        out = pd.DataFrame(plans, columns=[c.name for c in columns("plans")])
        ctx.write("plans", out.drop_duplicates("plan_id").reset_index(drop=True))
        ctx.write("frontier", pd.concat(fronts, ignore_index=True))
        ctx.write("sensitivity", pd.concat(sens, ignore_index=True))
