"""Monte Carlo forecast of segment condition (PLAN §8.6).

Approach (honest about what one survey can tell us)
---------------------------------------------------
One survey gives today's distress, not its rate of progression. So:

* *Starting point.* A segment with observed cracking (> ``INITIATED_EPS_PCT``) has already
  initiated; HDM-4's progression then depends only on that state. A segment with none is
  uninitiated and its remaining time to initiation is ``U(0, ICA)`` (its effective age is unknown).
  Ravelling is treated the same way with ``IRV``.
* *Rates* come from HDM-4 relationships with uncertain inputs: SNP, YE4, YAX, the four calibration
  factors, camera height (areas scale with ``h**2``) and drainage. Inputs that are properties of the
  corridor are shared by all segments within a draw; drainage and the unknown remaining
  initiation time are per segment.
* *Output* is the distribution of the IRC:82 rating at each horizon. We make no accuracy claim: with
  no time series the forecast is a defensible, inspectable projection with bounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from raasta.core.config import Config
from raasta.core.contracts import columns
from raasta.forecast import hdm4
from raasta.forecast.rating import RATED, rating_norm

FloatArray = NDArray[np.float64]
INITIATED_EPS_PCT = 0.1  # observed area above this means the distress has initiated
UNKNOWN_DF = (1.0, 5.0)  # drainage factor range when the drains are not visible (PLAN §8.5)
INF_CAP_YEARS = 100.0

PARAMS = ("snp", "ye4", "yax", "kcia", "kcpa", "kvi", "kvp", "height", "df")


@dataclass
class ForecastInputs:
    segment_ids: list[str]
    cracking: FloatArray
    ravelling: FloatArray
    potholes: FloatArray
    patching: FloatArray
    drainage_df: FloatArray
    drainage_unknown: NDArray[np.bool_]
    highway_class: str
    mmp: float
    horizons_years: dict[str, float]
    #: per segment multiplier of the cracking progression rate (crack sealing slows it); None = 1
    crack_progression_factor: FloatArray | None = None
    #: per segment share of a new surface's initiation time (NaN = not renewed); used after a
    #: treatment that resets the surface, whose remaining time to initiation is then ``life * ICA``
    fresh_life: FloatArray | None = None
    #: IRC:82 parameters in the rating; one set per run so treated and untreated states compare fairly
    rated: tuple[str, ...] = RATED


@dataclass
class SimResult:
    labels: list[str]
    rated: tuple[str, ...] = RATED
    rating: dict[str, FloatArray] = field(default_factory=dict)
    cracking: dict[str, FloatArray] = field(default_factory=dict)
    ravelling: dict[str, FloatArray] = field(default_factory=dict)
    potholes: dict[str, FloatArray] = field(default_factory=dict)
    t_eff: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))


# --------------------------------------------------------------------------------------------
# priors
# --------------------------------------------------------------------------------------------
def prior_quantile(name: str, q: float, cfg: Config, highway_class: str) -> float:
    """The ``q`` quantile of a sampled input's prior (``q = 0.5`` gives the median)."""
    from scipy.stats import norm

    f = cfg.forecast
    if name in ("snp", "ye4", "yax"):
        table = {"snp": f.snp_prior, "ye4": f.ye4_prior, "yax": f.yax_prior}[name][highway_class]
        return float(table.lo.value + q * (table.hi.value - table.lo.value))
    if name in ("kcia", "kcpa", "kvi", "kvp"):
        p = f.calibration_factors[name]
        return float(np.exp(p.mu.value + p.sigma.value * norm.ppf(q)))
    if name == "height":
        h = cfg.pipeline.projection.camera_height
        return float(h.lo_m.value + q * (h.hi_m.value - h.lo_m.value))
    if name == "df":
        values = [v.value for k, v in f.drainage_df.items() if k != "not_visible"]
        return float(min(values) + q * (max(values) - min(values)))
    raise KeyError(name)


def _draw(
    name: str, rng: np.random.Generator, draws: int, cfg: Config, hc: str, fixed: dict[str, float]
) -> FloatArray:
    if name in fixed:
        return np.full(draws, fixed[name], dtype=np.float64)
    if name in ("snp", "ye4", "yax", "height"):
        lo = prior_quantile(name, 0.0, cfg, hc)
        hi = prior_quantile(name, 1.0, cfg, hc)
        return np.asarray(rng.uniform(lo, hi, draws), dtype=np.float64)
    p = cfg.forecast.calibration_factors[name]
    return np.asarray(
        np.exp(p.mu.value + p.sigma.value * rng.standard_normal(draws)), dtype=np.float64
    )


# --------------------------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------------------------
def simulate(
    inp: ForecastInputs,
    cfg: Config,
    rng: np.random.Generator,
    draws: int | None = None,
    fixed: dict[str, float] | None = None,
) -> SimResult:
    """Simulate ``draws`` futures for every segment at every horizon.

    ``fixed`` holds named inputs (see ``PARAMS``) at given values instead of sampling them;
    ``df`` fixes the drainage factor of every segment.
    """
    fixed = fixed or {}
    unknown = set(fixed) - set(PARAMS)
    if unknown:
        raise KeyError(f"unknown inputs {sorted(unknown)}")
    d = draws or cfg.forecast.draws
    n = len(inp.segment_ids)
    h = cfg.forecast.hdm4
    hc = inp.highway_class
    p = {name: _draw(name, rng, d, cfg, hc, fixed) for name in PARAMS if name != "df"}
    col = lambda a: a[:, None]  # noqa: E731

    scale = (p["height"] / cfg.pipeline.projection.camera_height.nominal_m.value) ** 2
    a0 = col(scale) * inp.cracking[None, :]
    # A parameter the detectors cannot see (NaN) is left out of the rating. For the dynamics, unknown ravelling is
    # simulated like an observed clean surface (not started, random time to onset): it drives pothole growth, so
    # leaving it at NaN would lose the pothole forecast. That is optimistic where ravelling has in fact started.
    v0 = col(scale) * np.nan_to_num(inp.ravelling)[None, :]
    p0 = col(scale) * inp.potholes[None, :]
    patch = col(scale) * np.nan_to_num(inp.patching)[None, :]

    if "df" in fixed:
        df = np.full((d, n), fixed["df"], dtype=np.float64)
    else:
        df = np.broadcast_to(inp.drainage_df[None, :], (d, n)).copy()
        if inp.drainage_unknown.any():
            df[:, inp.drainage_unknown] = rng.uniform(
                *UNKNOWN_DF, size=(d, int(inp.drainage_unknown.sum()))
            )

    f = hdm4.wet_dry_ratio(inp.mmp, a0, df, h)
    ica = hdm4.cracking_initiation(col(p["snp"]) * f, col(p["ye4"]), col(p["kcia"]), h)
    irv = np.broadcast_to(hdm4.ravelling_initiation(col(p["yax"]), col(p["kvi"]), h), (d, n))

    init_c = a0 > INITIATED_EPS_PCT
    init_v = v0 > INITIATED_EPS_PCT
    rem_c = np.where(init_c, 0.0, rng.uniform(0.0, 1.0, (d, n)) * ica)
    rem_v = np.where(init_v, 0.0, rng.uniform(0.0, 1.0, (d, n)) * irv)
    if inp.fresh_life is not None:  # renewed surface: full life instead of an unknown age
        fresh = ~np.isnan(inp.fresh_life)[None, :]
        life = np.nan_to_num(inp.fresh_life)[None, :]
        rem_c = np.where(fresh, ica * life, rem_c)
        rem_v = np.where(fresh, irv * life, rem_v)

    cpf = np.ones(n) if inp.crack_progression_factor is None else inp.crack_progression_factor
    inc_c = lambda a: hdm4.cracking_increment(a, col(p["kcpa"]) * cpf[None, :], h)  # noqa: E731
    inc_v = lambda a: hdm4.ravelling_increment(a, col(p["yax"]), col(p["kvp"]), h)  # noqa: E731

    labels = list(inp.horizons_years)
    res = SimResult(labels=labels, rated=inp.rated)
    for label, tau in inp.horizons_years.items():
        t = np.full((d, n), tau)
        a_h = np.where(
            init_c,
            hdm4.advance(a0, t, inc_c),
            hdm4.advance(np.zeros_like(a0), np.maximum(0.0, t - rem_c), inc_c),
        )
        v_h = np.where(
            init_v,
            hdm4.advance(v0, t, inc_v),
            hdm4.advance(np.zeros_like(v0), np.maximum(0.0, t - rem_v), inc_v),
        )
        grow = hdm4.pothole_increment(
            (a0 + a_h) / 2.0,
            (v0 + v_h) / 2.0,
            df,
            inp.mmp,
            cfg.forecast.pothole_model["k_area_per_year"].value,
        )
        p_h = np.minimum(p0 + tau * grow, hdm4.MAX_AREA_PCT)
        q = {"cracking": a_h, "ravelling": v_h, "potholes": p_h, "patching": patch}
        res.rating[label] = rating_norm(q, cfg, inp.rated)
        res.cracking[label], res.ravelling[label], res.potholes[label] = a_h, v_h, p_h

    since = hdm4.years_to_reach(np.where(init_c, a0, 0.0), inc_c)
    res.t_eff = np.where(init_c, ica + since, ica - rem_c)
    return res


def summarise(
    sim: SimResult, segment_ids: list[str], horizons_m: dict[str, int], cfg: Config
) -> pd.DataFrame:
    """One row per segment and horizon with the ``forecast`` contract columns."""
    keep = cfg.irc82.preventive_before_rating.value
    poor = cfg.irc82.bands.poor_max.value
    t_eff = np.nan_to_num(np.where(np.isfinite(sim.t_eff), sim.t_eff, np.nan), nan=INF_CAP_YEARS)
    t_med = np.median(t_eff, axis=0)
    rows: list[dict[str, object]] = []
    for label in sim.labels:
        r = sim.rating[label]
        p10, p50, p90 = np.percentile(r, [10, 50, 90], axis=0)
        for i, sid in enumerate(segment_ids):
            rows.append(
                {
                    "segment_id": sid,
                    "horizon_m": horizons_m[label],
                    "horizon_label": label,
                    "rating_p10": float(p10[i]),
                    "rating_p50": float(p50[i]),
                    "rating_p90": float(p90[i]),
                    "cracking_p50": float(np.median(sim.cracking[label][:, i])),
                    "ravelling_p50": float(np.median(sim.ravelling[label][:, i]))
                    if "ravelling" in sim.rated
                    else None,
                    "potholes_p50": float(np.median(sim.potholes[label][:, i])),
                    "p_below_2": float(np.mean(r[:, i] <= keep + 1e-9)),
                    "p_below_1_1": float(np.mean(r[:, i] <= poor + 1e-9)),
                    "t_eff_years": float(t_med[i]),
                }
            )
    return pd.DataFrame(
        rows, columns=[c.name for c in columns("forecast")]
    )  # no rows: an empty table with the columns
