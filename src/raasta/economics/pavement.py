"""Pavement benefit, cost of waiting and trigger month from paired Monte Carlo runs (PLAN §8.9, §8.14).

Benefit
-------
For a segment, ``C_future`` is the cost of the work that would then be needed at the benefit horizon
``H`` (default 12 months): renewal if the IRC:82 rating has reached 2.0, plus the extra for
strengthening if it has reached 1.0, plus patching of the pothole area. The pavement benefit of a
treatment is ``E[C_future | untreated] - E[C_future | treated]``. Treated and untreated futures are
simulated with the **same random draws**, so differences are caused by the treatment, not by noise.
Bounds are the 10th and 90th percentiles of the draw-by-draw difference.

This is an avoided-agency-cost measure. For a segment that has already failed a renewal avoids
exactly its own cost (benefit/cost = 1), so the optimiser breaks such ties by the segment's current
rating, as IRC:82 §9.5 prioritises renewals by ascending rating.

Cost of waiting
---------------
If the treatment is deferred by ``m`` months the work needed is judged from the *untreated* state at
month ``m``: preventive treatments escalate to renewal when the rating has reached 2.0, renewals to
strengthening at 1.0, pothole patches grow with the pothole area (capped at 5x).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from raasta.core.config import Config
from raasta.forecast.montecarlo import ForecastInputs, SimResult, simulate

FloatArray = NDArray[np.float64]
PREVENTIVE = ("CRACK_SEAL", "MICRO_SURF")
DELAY_MONTHS = (3, 6, 12)
MONTHS = tuple(range(0, 25))
POTHOLE_GROWTH_CAP = 5.0


@dataclass(frozen=True)
class Costs:
    """Segment-level unit costs in rupees."""

    renewal: float
    strengthen: float
    patch_per_m2: float


def segment_costs(area_m2: float, cfg: Config) -> Costs:
    c = cfg.costs.items
    return Costs(
        renewal=area_m2 * c["renewal_bc_30_40"].rate_inr.value,
        strengthen=area_m2 * c["investigate_strengthen"].rate_inr.value,
        patch_per_m2=c["pothole_patch"].rate_inr.value,
    )


def with_horizons(inp: ForecastInputs) -> ForecastInputs:
    return replace(inp, horizons_years={str(m): m / 12.0 for m in MONTHS})


def apply_treatment(
    inp: ForecastInputs,
    code: str,
    mask: NDArray[np.bool_],
    cfg: Config,
    df_after: FloatArray | None = None,
) -> ForecastInputs:
    """A copy of the inputs with a treatment's effect applied to the segments in ``mask``."""
    t = next(x for x in cfg.treatments.treatments if x.code == code)
    eff = {k: v.value for k, v in t.effects.items()}
    ellipse = cfg.pipeline.projection.pothole_ellipse_factor
    cracking, ravelling = inp.cracking.copy(), inp.ravelling.copy()
    potholes, patching = inp.potholes.copy(), inp.patching.copy()
    df, unknown = inp.drainage_df.copy(), inp.drainage_unknown.copy()
    cpf = (
        np.ones(len(cracking))
        if inp.crack_progression_factor is None
        else inp.crack_progression_factor.copy()
    )
    fresh = np.full(len(cracking), np.nan) if inp.fresh_life is None else inp.fresh_life.copy()

    if "adds_patching_fraction" in eff:  # the patched box becomes patching area
        patching[mask] += potholes[mask] / ellipse * eff["adds_patching_fraction"]
    if eff.get("reset_cracking"):
        cracking[mask] = 0.0
    if eff.get("reset_ravelling"):
        ravelling[mask] = 0.0
    if eff.get("reset_potholes"):
        potholes[mask] = 0.0
    if eff.get("reset_patching"):
        patching[mask] = 0.0
    if "crack_progression_factor" in eff:
        cpf[mask] = eff["crack_progression_factor"]
    if "life_factor" in eff:
        fresh[mask] = eff["life_factor"]
    if "drainage_df_after" in eff:
        df[mask] = df_after[mask] if df_after is not None else eff["drainage_df_after"]
        unknown[mask] = False
    return replace(
        inp,
        cracking=cracking,
        ravelling=ravelling,
        potholes=potholes,
        patching=patching,
        drainage_df=df,
        drainage_unknown=unknown,
        crack_progression_factor=cpf,
        fresh_life=fresh,
    )


def future_cost(
    sim: SimResult, i: int, label: str, area_m2: float, costs: Costs, cfg: Config
) -> FloatArray:
    """Cost per draw of the work needed at horizon ``label`` for segment ``i``."""
    rating = sim.rating[label][:, i]
    ellipse = cfg.pipeline.projection.pothole_ellipse_factor
    patch_m2 = sim.potholes[label][:, i] / 100.0 * area_m2 / ellipse
    keep = cfg.irc82.preventive_before_rating.value
    poor = cfg.irc82.bands.poor_max.value
    cost = (rating <= keep + 1e-9) * costs.renewal
    cost = cost + (rating <= poor + 1e-9) * max(costs.strengthen - costs.renewal, 0.0)
    return np.asarray(cost + patch_m2 * costs.patch_per_m2, dtype=np.float64)


def _bounds(draws: FloatArray) -> tuple[float, float, float]:
    mean = float(draws.mean())
    lo, hi = np.percentile(draws, [10, 90])
    return mean, float(min(lo, mean)), float(max(hi, mean))


def needed_cost(
    code: str, sim_untreated: SimResult, i: int, label: str, cost_now: float, costs: Costs
) -> FloatArray:
    """Cost per draw of ``code`` if done at the month given by ``label`` (see module docstring)."""
    d = sim_untreated.rating[label].shape[0]
    rating = sim_untreated.rating[label][:, i]
    if code in PREVENTIVE:
        return cost_now + (rating <= 2.0 + 1e-9) * max(costs.renewal - cost_now, 0.0)
    if code == "RENEWAL_BC_30_40":
        return cost_now + (rating <= 1.0 + 1e-9) * max(costs.strengthen - cost_now, 0.0)
    if code == "POTHOLE_PATCH":
        now = np.maximum(sim_untreated.potholes["0"][:, i], 1e-9)
        ratio = np.clip(sim_untreated.potholes[label][:, i] / now, 1.0, POTHOLE_GROWTH_CAP)
        return cost_now * ratio
    return np.full(d, cost_now)


def trigger_month(sim_untreated: SimResult, i: int, at_risk_p: float) -> int | None:
    """First month in which the untreated segment has reached rating 2.0 with probability >= ``at_risk_p``."""
    for m in MONTHS:
        if float(np.mean(sim_untreated.rating[str(m)][:, i] <= 2.0 + 1e-9)) >= at_risk_p:
            return m
    return None


def run_scenarios(
    inp: ForecastInputs, scenarios: dict[str, ForecastInputs], cfg: Config, seed: int
) -> tuple[SimResult, dict[str, SimResult]]:
    """Untreated and treated simulations with identical random draws (same seed and shapes)."""
    base = simulate(with_horizons(inp), cfg, np.random.default_rng(seed))
    treated = {
        k: simulate(with_horizons(v), cfg, np.random.default_rng(seed))
        for k, v in scenarios.items()
    }
    return base, treated
