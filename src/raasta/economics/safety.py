"""Safety benefit of a safety-asset treatment in rupees (PLAN §8.9).

``B = baseline_FSI * exposure_km * geometry_multiplier * (1 - CMF) * cost_per_FSI * years``

* ``baseline_FSI``: fatal + serious-injury events per km-year (placeholder until MoRTH data is used);
* ``geometry_multiplier``: iRAP-style factor for sharp curves, junctions, bridge approaches, schools
  (the largest one that applies; placeholders);
* ``CMF``: crash modification factor of the asset (US studies from the FHWA CMF Clearinghouse,
  applied with wide bounds);
* ``cost_per_FSI = VSL * (fatal_share + (1 - fatal_share) * serious_injury_fraction)`` with
  ``VSL = 70 * GDP per capita`` (iRAP rule of thumb; the 60-80 range gives the bounds).

Several treatments on one stretch are added up although CMFs combine multiplicatively, so the sum
is an upper bound for that stretch (stated in ADR-008). Replacing a degraded asset recovers only the
share of the effect that was lost (``degraded_effect_loss``).
"""

from __future__ import annotations

from raasta.core.config import Config

Bounds = tuple[float, float, float]  # (mean, lo, hi)


def cost_per_fsi(cfg: Config, vsl_multiplier: float | None = None) -> float:
    s = cfg.safety
    vsl = (
        vsl_multiplier if vsl_multiplier is not None else s.vsl_multiplier.value
    ) * s.gdp_per_capita_inr.value
    share = s.fatal_share_of_fsi.value
    return float(vsl * (share + (1.0 - share) * s.serious_injury_fraction.value))


def asset_benefit(
    cmf_key: str,
    exposure_length_m: float,
    multiplier: float,
    degraded: bool,
    cfg: Config,
    horizon_months: int | None = None,
) -> Bounds:
    """Benefit in rupees over ``horizon_months`` (default ``safety.horizon_months``) as ``(mean, lo, hi)``."""
    s = cfg.safety
    cmf = s.cmf[cmf_key]
    years = (horizon_months if horizon_months is not None else s.horizon_months) / 12.0
    exposure = s.baseline_fsi_per_km_year.value * (exposure_length_m / 1000.0) * multiplier * years
    loss = s.degraded_effect_loss.value if degraded else 1.0
    v_lo, v_hi = s.vsl_multiplier_range

    def one(c: float, vsl: float) -> float:
        return max(0.0, exposure * (1.0 - c) * loss * cost_per_fsi(cfg, vsl))

    mean = one(cmf.central.value, s.vsl_multiplier.value)
    lo = one(cmf.hi, v_lo)  # weakest effect, lowest value of life
    hi = one(cmf.lo, v_hi)  # strongest effect, highest value of life
    return mean, min(lo, mean), max(hi, mean)


def geometry_multiplier(feature_types: list[tuple[str, bool]], cfg: Config) -> float:
    """Largest risk multiplier among ``(feature type, warrants curve sign)`` pairs, else baseline."""
    m = cfg.safety.risk_multipliers
    best = m["baseline"].value
    for kind, sharp in feature_types:
        key = {
            "curve": "sharp_curve" if sharp else "baseline",
            "reverse_bend": "sharp_curve",
            "junction": "junction",
            "bridge": "bridge_approach",
            "school": "school",
        }.get(kind, "baseline")
        best = max(best, m[key].value)
    return float(best)
