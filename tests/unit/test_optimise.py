"""Tests for the budget optimiser, frontier, sensitivity and stage S15 (task D11, PLAN §8.10)."""

from __future__ import annotations

import json
import time
from itertools import pairwise, product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.optimise.frontier import budget_grid, frontier, unlimited_cost
from raasta.optimise.mckp import PRIORITY_SCALE, SUPERSEDES, Plan, solve
from raasta.optimise.sensitivity import sensitivity
from raasta.stages import build_registry
from raasta.stages.s15_plans import plan_json


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


def item(
    i: int,
    cost: float,
    pav: float = 0.0,
    saf: float = 0.0,
    *,
    group: str | None = None,
    must: bool = False,
    rating: float | None = None,
    conflicts: list[str] | None = None,
    code: str = "SIGN_INSTALL",
    target: str | None = None,
    ttype: str = "finding",
) -> dict[str, Any]:
    return {
        "iv_id": f"iv_{i:03d}",
        "group_id": group,
        "target_type": ttype,
        "target_id": target or f"t{i}",
        "treatment_code": code,
        "qty": 1.0,
        "unit": "each",
        "cost_inr": cost,
        "benefit_pav_inr": pav,
        "benefit_pav_lo": pav * 0.5,
        "benefit_pav_hi": pav * 1.5,
        "benefit_safety_inr": saf,
        "benefit_safety_lo": saf * 0.5,
        "benefit_safety_hi": saf * 1.5,
        "delay_cost_3m": saf / 4,
        "delay_cost_3m_lo": saf / 8,
        "delay_cost_3m_hi": saf / 3,
        "delay_cost_6m": saf / 2,
        "delay_cost_6m_lo": saf / 4,
        "delay_cost_6m_hi": saf / 1.5,
        "delay_cost_12m": saf,
        "delay_cost_12m_lo": saf / 2,
        "delay_cost_12m_hi": saf * 1.5,
        "trigger_month": None,
        "must_do": must,
        "rating_now": rating,
        "conflicts_with": conflicts or [],
        "rationale": "",
        "citations": [],
    }


def table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["trigger_month"] = df["trigger_month"].astype("Int64")
    return df


def ids(plan: Plan) -> set[str]:
    return set(plan.selected)


# =============================== brute-force equivalence =======================================
def brute(
    items: pd.DataFrame, budget: int, lam: float, enforce: bool, min_bcr: float
) -> tuple[str, tuple[int, int, int]]:
    """Enumerate every subset; mirrors the model's rounding. Returns (status, (value, priority, -cost))."""
    n = len(items)
    cost = np.rint(items["cost_inr"].to_numpy(float)).astype(int)
    value = np.rint(
        items["benefit_pav_inr"].to_numpy(float) + lam * items["benefit_safety_inr"].to_numpy(float)
    ).astype(int)
    rating = items["rating_now"].to_numpy(float)
    prio = np.where(
        np.isnan(rating), 0, np.rint((3.0 - np.nan_to_num(rating)) * PRIORITY_SCALE)
    ).astype(int)
    ids_ = items["iv_id"].tolist()
    idx = {k: i for i, k in enumerate(ids_)}
    groups: dict[str, list[int]] = {}
    for i, g in enumerate(items["group_id"]):
        if pd.notna(g):
            groups.setdefault(str(g), []).append(i)
    pairs = {
        tuple(sorted((i, idx[j])))
        for i, lst in enumerate(items["conflicts_with"])
        for j in lst
        if j in idx
    }
    must = [i for i, m in enumerate(items["must_do"]) if m] if enforce else []
    codes = items["treatment_code"].tolist()
    sup = {
        i: [
            j
            for j in groups.get(str(items["group_id"].iloc[i]), [])
            if codes[j] in SUPERSEDES.get(codes[i], frozenset())
        ]
        for i in must
    }
    forced = set(must)
    bad = {i for i in range(n) if i not in forced and value[i] < min_bcr * cost[i]}

    best_budget: tuple[int, int, int] | None = None
    best_free: int | None = None
    for bits in product((0, 1), repeat=n):
        sel = [i for i in range(n) if bits[i]]
        s = set(sel)
        if (
            s & bad
            or any(len(s & set(g)) > 1 for g in groups.values())
            or any(i in s and j in s for i, j in pairs)
        ):
            continue
        if any(not (i in s or any(j in s for j in sup[i])) for i in must):
            continue
        c = int(sum(cost[i] for i in sel))
        key = (int(sum(value[i] for i in sel)), int(sum(prio[i] for i in sel)), -c)
        best_free = c if best_free is None else min(best_free, c)
        if c <= budget and (best_budget is None or key > best_budget):
            best_budget = key
    if best_budget is not None:
        return "ok", best_budget
    return (
        ("must_do_exceeds_budget", (0, 0, -(best_free if best_free is not None else 0)))
        if best_free is not None
        else ("infeasible", (0, 0, 0))
    )


def random_items(rng: np.random.Generator, n: int) -> pd.DataFrame:
    rows = []
    n_groups = int(rng.integers(1, 4))
    for i in range(n):
        in_group = rng.random() < 0.55
        rows.append(
            item(
                i,
                float(rng.integers(100, 4000)),
                float(rng.integers(0, 9000)),
                float(rng.integers(0, 9000)) if rng.random() < 0.5 else 0.0,
                group=f"g{int(rng.integers(n_groups))}" if in_group else None,
                must=bool(rng.random() < 0.1),
                rating=float(np.round(rng.uniform(1, 3), 1)) if rng.random() < 0.6 else None,
                code="POTHOLE_PATCH"
                if rng.random() < 0.15
                else ("RENEWAL_BC_30_40" if rng.random() < 0.3 else "SIGN_INSTALL"),
            )
        )
    for i in range(n):  # a few symmetric conflicts
        if rng.random() < 0.15:
            j = int(rng.integers(n))
            if j != i:
                rows[i]["conflicts_with"] = sorted({*rows[i]["conflicts_with"], f"iv_{j:03d}"})
                rows[j]["conflicts_with"] = sorted({*rows[j]["conflicts_with"], f"iv_{i:03d}"})
    return table(rows)


@pytest.mark.parametrize("seed", range(60))
def test_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    items = random_items(rng, int(rng.integers(6, 13)))
    budget = int(rng.integers(0, 14000))
    lam = float(rng.choice([0.0, 0.5, 1.0, 2.0]))
    enforce = bool(rng.random() < 0.85)
    min_bcr = float(rng.choice([0.0, 0.0, 1.0]))
    status, expected = brute(items, budget, lam, enforce, min_bcr)
    plan = solve(items, budget, lam=lam, enforce_must_do=enforce, min_benefit_cost_ratio=min_bcr)
    chosen = items[items["iv_id"].isin(plan.selected)]
    cost = int(np.rint(chosen["cost_inr"]).sum())
    if status == "ok":
        assert plan.status == "optimal" and cost <= budget
        value = int(np.rint(chosen["benefit_pav_inr"] + lam * chosen["benefit_safety_inr"]).sum())
        rating = chosen["rating_now"].to_numpy(float)
        prio = int(
            np.where(
                np.isnan(rating), 0, np.rint((3.0 - np.nan_to_num(rating)) * PRIORITY_SCALE)
            ).sum()
        )
        assert (value, prio, -cost) == expected
    elif status == "must_do_exceeds_budget":
        assert plan.status == "must_do_exceeds_budget" and cost == -expected[2]
        assert plan.shortfall_inr == cost - budget > 0
    else:
        assert plan.status == "infeasible"


def test_matches_brute_force_on_larger_instances() -> None:
    for seed in (101, 102, 103):
        rng = np.random.default_rng(seed)
        items = random_items(rng, 15)
        for budget in (3000, 9000, 20000):
            status, expected = brute(items, budget, 1.0, True, 0.0)
            plan = solve(items, budget)
            if status == "ok":
                chosen = items[items["iv_id"].isin(plan.selected)]
                value = int(np.rint(chosen["benefit_pav_inr"] + chosen["benefit_safety_inr"]).sum())
                assert value == expected[0]


# =============================== constraints and behaviour =====================================
def test_budget_zero_and_unlimited() -> None:
    items = table([item(0, 100, saf=500), item(1, 200, saf=900), item(2, 300, saf=100)])
    assert solve(items, 0).selected == []
    full = solve(items, 10**9)
    assert ids(full) == {"iv_000", "iv_001", "iv_002"} and full.status == "optimal"
    assert full.totals["unspent_inr"] == 10**9 - 600


def test_knapsack_choice() -> None:
    items = table([item(0, 5, saf=10), item(1, 4, saf=40), item(2, 6, saf=30), item(3, 3, saf=50)])
    plan = solve(items, 10)
    assert ids(plan) == {"iv_001", "iv_003"} and plan.totals["benefit_inr"] == 90
    assert plan.totals["cost_inr"] == 7


def test_group_allows_one_item() -> None:
    items = table(
        [
            item(0, 100, pav=300, group="g"),
            item(1, 150, pav=500, group="g"),
            item(2, 50, pav=100, group="h"),
        ]
    )
    plan = solve(items, 10_000)
    assert ids(plan) == {"iv_001", "iv_002"}  # the better of the group plus the other group's item


def test_conflicting_items_are_not_both_selected() -> None:
    items = table(
        [
            item(0, 100, saf=500, conflicts=["iv_001"]),
            item(1, 100, saf=400, conflicts=["iv_000"]),
            item(2, 100, saf=50),
        ]
    )
    assert ids(solve(items, 10_000)) == {"iv_000", "iv_002"}
    one_sided = items.copy()
    one_sided.at[1, "conflicts_with"] = []  # declared on one side only is still enforced
    assert ids(solve(one_sided, 10_000)) == {"iv_000", "iv_002"}


def test_must_do_is_forced_even_when_not_beneficial() -> None:
    items = table([item(0, 100, saf=0, must=True), item(1, 100, saf=500)])
    assert ids(solve(items, 250)) == {"iv_000", "iv_001"}
    assert ids(solve(items, 150)) == {"iv_000"}  # must-do first; the rest only if there is money
    assert ids(solve(items, 150, enforce_must_do=False)) == {"iv_001"}


def test_must_do_exceeding_budget_reports_shortfall() -> None:
    items = table([item(0, 400, must=True), item(1, 300, must=True), item(2, 50, saf=900)])
    plan = solve(items, 500)
    assert plan.status == "must_do_exceeds_budget" and plan.shortfall_inr == 200
    assert ids(plan) == {"iv_000", "iv_001"} and plan.totals["cost_inr"] == 700
    assert plan.totals["unspent_inr"] == -200


def test_must_do_patch_is_satisfied_by_a_renewal() -> None:
    items = table(
        [
            item(
                0,
                100,
                pav=100,
                group="pav_s",
                must=True,
                code="POTHOLE_PATCH",
                rating=1.0,
                target="s",
                ttype="segment",
            ),
            item(
                1,
                700,
                pav=5000,
                group="pav_s",
                code="RENEWAL_BC_30_40",
                rating=1.0,
                target="s",
                ttype="segment",
            ),
        ]
    )
    assert ids(solve(items, 1000)) == {
        "iv_001"
    }  # the renewal resets the potholes: the patch is not needed
    assert ids(solve(items, 300)) == {"iv_000"}  # not enough for the renewal: patch the potholes


def test_eligibility_by_benefit_cost_ratio() -> None:
    items = table([item(0, 100, saf=50), item(1, 100, saf=150), item(2, 100, saf=10, must=True)])
    plan = solve(items, 10_000, min_benefit_cost_ratio=1.0)
    assert ids(plan) == {"iv_001", "iv_002"}  # below-ratio item excluded, must-do kept regardless
    assert ids(solve(items, 10_000)) == {"iv_000", "iv_001", "iv_002"}


def test_priority_tie_break_prefers_the_worse_segment() -> None:
    items = table(
        [
            item(0, 100, pav=1000, rating=2.0, group="a", target="a", ttype="segment"),
            item(1, 100, pav=1000, rating=1.2, group="b", target="b", ttype="segment"),
        ]
    )
    assert ids(solve(items, 100)) == {
        "iv_001"
    }  # same benefit and cost: ascending rating first (IRC:82 §9.5)


def test_cost_tie_break_prefers_the_cheaper_plan() -> None:
    items = table([item(0, 300, saf=1000), item(1, 100, saf=1000)])
    plan = solve(items, 10_000)
    assert ids(plan) == {"iv_000", "iv_001"}  # both fit; benefit is additive
    items2 = table([item(0, 300, saf=1000, group="g"), item(1, 100, saf=1000, group="g")])
    assert ids(solve(items2, 10_000)) == {"iv_001"}  # same benefit, the cheaper one wins


def test_lambda_weights_safety_against_pavement() -> None:
    items = table(
        [
            item(0, 100, pav=500, group="p", target="s", ttype="segment", rating=2.0),
            item(1, 100, saf=400),
        ]
    )
    assert ids(solve(items, 100, lam=1.0)) == {"iv_000"}
    assert ids(solve(items, 100, lam=2.0)) == {"iv_001"}
    assert ids(solve(items, 100, lam=0.0)) == {"iv_000"}


def test_deterministic_and_input_order_independent() -> None:
    rng = np.random.default_rng(4)
    items = random_items(rng, 30)
    a, b = solve(items, 15_000), solve(items, 15_000)
    assert a.selected == b.selected
    shuffled = items.sample(frac=1.0, random_state=1).reset_index(drop=True)
    c = solve(shuffled, 15_000)
    assert (
        c.totals["benefit_inr"] == a.totals["benefit_inr"]
        and c.totals["cost_inr"] == a.totals["cost_inr"]
    )


def test_empty_items_and_bad_budget() -> None:
    plan = solve(table([item(0, 1)]).iloc[0:0], 1000)
    assert plan.selected == [] and plan.status == "optimal" and plan.totals["n_selected"] == 0
    with pytest.raises(ValueError):
        solve(table([item(0, 1)]), -1)


def test_totals() -> None:
    items = table(
        [
            item(
                0,
                700,
                pav=2000,
                group="pav_s0",
                code="RENEWAL_BC_30_40",
                target="s0",
                ttype="segment",
                rating=1.5,
            ),
            item(
                1,
                100,
                pav=300,
                group="pav_s1",
                code="POTHOLE_PATCH",
                target="s1",
                ttype="segment",
                rating=2.8,
            ),
            item(2, 50, saf=900, code="SIGN_REPLACE"),
            item(3, 20, pav=60, code="DRAIN_CLEAR", target="s2", ttype="segment"),
        ]
    )
    plan = solve(items, 10_000, segment_lengths={"s0": 100.0, "s1": 100.0, "s2": 100.0})
    t = plan.totals
    assert t["n_selected"] == 4 and t["cost_inr"] == 870 and t["unspent_inr"] == 10_000 - 870
    assert t["km_treated"] == pytest.approx(
        0.1
    )  # renewal only: patches and drains are not segment treatments
    assert t["assets_fixed"] == 1 and t["potholes_patched"] == 1
    assert t["benefit_pav"] == 2360 and t["benefit_safety"] == 900 and t["benefit_inr"] == 3260
    assert t["benefit_lo_inr"] == pytest.approx(0.5 * 3260) and t[
        "benefit_hi_inr"
    ] == pytest.approx(1.5 * 3260)


def test_plan_json_deferred_and_cost_of_waiting() -> None:
    items = table([item(0, 100, saf=900), item(1, 100, saf=400), item(2, 100, saf=100)])
    plan = solve(items, 100)
    doc = plan_json(plan, items)
    assert [d["iv_id"] for d in doc["deferred"]] == sorted(plan.deferred)
    waiting = doc["deferred_cost_of_waiting"]
    assert waiting["12m"]["mean"] == pytest.approx(400 + 100) and waiting["3m"][
        "mean"
    ] == pytest.approx(125)
    assert waiting["12m"]["lo"] <= waiting["12m"]["mean"] <= waiting["12m"]["hi"]
    assert doc["params"]["status"] == "optimal" and doc["totals"]["n_selected"] == 1


# =============================== performance ===================================================
def random_corridor_items(n: int, seed: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        grouped = i % 3 == 0
        rows.append(
            item(
                i,
                float(rng.integers(500, 200_000)),
                pav=float(rng.integers(0, 400_000)),
                saf=0.0 if grouped else float(rng.integers(0, 500_000)),
                group=f"g{i // 6}" if grouped else None,
                rating=float(rng.uniform(1, 3)) if grouped else None,
            )
        )
    return table(rows)


def test_solve_time_on_a_thousand_items() -> None:
    """Measured about 0.9 s on a laptop; the bound leaves room for slower CI machines."""
    items = random_corridor_items(1000)
    t0 = time.perf_counter()
    plan = solve(items, 15_000_000)
    elapsed = time.perf_counter() - t0
    assert plan.status in ("optimal", "feasible")
    assert elapsed < 6.0, f"one solve took {elapsed:.1f}s"


def test_frontier_time_at_realistic_size() -> None:
    """A 25 km corridor yields a few hundred works; 25 budgets took about 2 s for 300 (PLAN §7: <= 30 s)."""
    items = random_corridor_items(300)
    t0 = time.perf_counter()
    fr = frontier(items, "standard", 1.0, 25, 5.0, None, 1.0)
    elapsed = time.perf_counter() - t0
    assert len(fr) == 25 and elapsed < 30.0, f"frontier took {elapsed:.1f}s"


# =============================== frontier and sensitivity ======================================
def make_realistic() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = [
        item(i, float(rng.integers(1000, 30_000)), saf=float(rng.integers(20_000, 300_000)))
        for i in range(8)
    ]
    rows += [
        item(
            100 + i,
            float(rng.integers(50_000, 300_000)),
            pav=float(rng.integers(5_000, 400_000)),
            group=f"pav_{i}",
            rating=float(np.round(rng.uniform(1, 3), 1)),
            code="RENEWAL_BC_30_40",
            target=f"s{i}",
            ttype="segment",
        )
        for i in range(5)
    ]
    rows.append(item(200, 12_000, must=True, saf=100_000))
    return table(rows)


def test_budget_grid_is_denser_at_the_low_end() -> None:
    g = budget_grid(1_000_000, 25)
    assert g[0] == 0 and g[-1] == 1_000_000 and g == sorted(g) and len(set(g)) == len(g)
    assert g[12] < 0.3 * 1_000_000  # the middle point is well below the middle budget


def test_frontier_is_monotone_and_ends_at_the_top(cfg: Config) -> None:
    items = make_realistic()
    fr = frontier(items, "standard", 1.0, 25, 5.0, None, 1.0)
    assert len(fr) == 25 and fr["budget_inr"].is_unique and set(fr["scenario"]) == {"standard"}
    assert (
        fr["benefit_p50"].is_monotonic_increasing
        or (fr["benefit_p50"].diff().dropna() >= -1e-6).all()
    )
    top = unlimited_cost(items, 1.0, 5.0, 1.0)
    assert fr["budget_inr"].iloc[-1] == top and fr["cost_inr"].iloc[-1] == pytest.approx(top, abs=1)
    ok = fr[fr["budget_inr"] >= 12_000]  # the must-do item costs 12,000
    assert (ok["cost_inr"] <= ok["budget_inr"] + 1e-6).all()
    below = fr[fr["budget_inr"] < 12_000]
    assert (below["cost_inr"] == 12_000).all()  # must-do shortfall is visible as cost above budget
    assert (fr["benefit_lo"] <= fr["benefit_hi"]).all()


def test_sensitivity_rows(cfg: Config) -> None:
    items = make_realistic()
    s = sensitivity(items, 150_000, cfg, 1.0, 5.0, 1.0)
    assert list(s["assumption"]) == [
        "vsl_low",
        "vsl_high",
        "benefit_p10",
        "benefit_p90",
        "cost_plus_20",
        "cost_minus_20",
    ]
    assert s["jaccard"].between(0, 1).all() and s["n_selected"].ge(0).all()
    assert s["kendall_tau"].dropna().between(-1, 1).all()
    # raising or lowering only the value of life never reorders items that are all safety works
    only_safety = table([item(i, 1000.0 + 100 * i, saf=5000.0 + 700 * i) for i in range(6)])
    s2 = sensitivity(only_safety, 3500, cfg, 1.0, 5.0, 0.0).set_index("assumption")
    assert s2.loc["vsl_low", "jaccard"] == 1.0 and s2.loc[
        "vsl_high", "kendall_tau"
    ] == pytest.approx(1.0)


# =============================== stage S15 =====================================================
@pytest.fixture(scope="module")
def run(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    m = RunManager(tmp_path_factory.mktemp("data"), build_registry(), cfg, "synthetic")
    m.execute()
    return m.run_dir


@pytest.mark.parametrize(
    ("scenario", "artefact"),
    [("standard", "interventions"), ("pre_monsoon", "interventions_monsoon")],
)
def test_stage_outputs_on_fixture(run: Path, cfg: Config, scenario: str, artefact: str) -> None:
    iv = read_artefact(artefact, run / "S14_interventions")
    plans = read_artefact("plans", run / "S15_plans")
    plans = plans[plans["scenario"] == scenario]
    fr = read_artefact("frontier", run / "S15_plans")
    fr = fr[fr["scenario"] == scenario]
    sens = read_artefact("sensitivity", run / "S15_plans")
    sens = sens[sens["scenario"] == scenario]
    assert len(plans) == len(cfg.pipeline.planning.stored_budget_fractions) == 4
    assert plans["plan_id"].is_unique and len(fr) == 25 and len(sens) == 6
    plans = plans.sort_values("budget_inr")
    totals = [json.loads(t) for t in plans["totals"]]
    assert all(b["benefit_inr"] >= a["benefit_inr"] - 1e-6 for a, b in pairwise(totals))
    must_cost = iv[iv["must_do"]]["cost_inr"].sum()
    for p, t in zip(plans.itertuples(), totals, strict=True):
        assert set(p.selected_iv_ids) <= set(iv["iv_id"])
        if p.budget_inr >= must_cost:
            assert t["cost_inr"] <= p.budget_inr + 1
            assert set(iv[iv["must_do"]]["iv_id"]) <= set(p.selected_iv_ids)
        doc = json.loads(p.deferred_cost_of_waiting)
        assert set(doc) == {"3m", "6m", "12m"} and doc["3m"]["mean"] <= doc["12m"]["mean"] + 1e-6
        assert len(json.loads(p.deferred)) + len(p.selected_iv_ids) == len(iv)
    assert plans["budget_inr"].max() == pytest.approx(fr["budget_inr"].max(), abs=1)
    for p in (
        plans.itertuples()
    ):  # no plan buys an item that returns less than it costs (unless must-do)
        chosen = iv[iv["iv_id"].isin(p.selected_iv_ids) & ~iv["must_do"]]
        assert (
            (chosen["benefit_pav_inr"] + chosen["benefit_safety_inr"]) >= chosen["cost_inr"] - 1
        ).all()


def test_stage_is_cached_and_deterministic(cfg: Config, run: Path, tmp_path: Path) -> None:
    again = RunManager(
        run.parent.parent, build_registry(), cfg, "synthetic", run_id=run.name
    ).execute()
    assert again.ran == []
    other = RunManager(tmp_path / "d", build_registry(), cfg, "synthetic")
    other.execute()
    a = read_artefact("plans", run / "S15_plans")
    b = read_artefact("plans", other.run_dir / "S15_plans")
    assert a["totals"].tolist() == b["totals"].tolist()
