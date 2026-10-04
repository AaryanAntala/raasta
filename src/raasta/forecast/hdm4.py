"""HDM-4 bituminous (AC) deterioration relationships used by the forecast (PLAN §8.6).

Sources and status
------------------
Equations are the simplified forms for AC pavements on unstabilised base in WSDOT Research Report
T2695 Task 26 (2004), chapter 3, which reproduce Odoki & Kerali (2000). Equation numbers below refer
to that report. **Verified from the primary text:** 3.6, 3.7, 3.11-3.13, 3.30, 3.31.

HDM-4 is an *annual* model: each analysis year adds an increment computed from the state at the
start of the year. Within a year we interpolate linearly (``advance``); we do not model seasonality.

Variables (all areas in percent of carriageway area, ages in years)
* ``SNP``  adjusted structural number; ``YE4`` million equivalent standard axles per lane per year
* ``YAX``  million axles of all motorised vehicles per lane per year; ``MMP`` mean monthly rain (mm)
* ``ACA``  all structural cracking; ``ARV`` ravelling; ``APOT`` pothole area
* ``K*``   calibration factors (country specific; priors in ``configs/forecast.yaml``)

**Assumptions that are NOT HDM-4 text (provisional, PLAN Appendix B item 5):**
* the effective structural number is ``SNP * f`` with ``f`` from eq. 3.6, and drainage scales the
  moisture term of ``f`` by ``1 + beta * (DF - 1)``;
* observed IRC "cracking %" is treated as ``ACA`` (transverse thermal cracking is not separated);
* the pothole model is an empirical placeholder, not the HDM-4 pothole equations.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from raasta.core.config import Hdm4Cfg

FloatArray = NDArray[np.float64]
MIN_AREA_PCT = 0.5  # HDM-4: ACAa = MAX(ACAa, 0.5) (eq. 3.13); initiation is 0.5 % area
MAX_AREA_PCT = 100.0


def wet_dry_ratio(
    mmp: FloatArray | float,
    acra: FloatArray | float,
    drainage_df: FloatArray | float,
    h: Hdm4Cfg,
    kf: float = 1.0,
) -> FloatArray:
    """Wet/dry season structural-number ratio ``f`` (eq. 3.6) with the drainage extension.

    ``f = Kf * [1 - 0.075 * (1 - exp(-0.01 * MMP)) * (1 + 0.02 * ACRA) * (1 + beta * (DF - 1))]``;
    with ``DF = 1`` (good drainage) this is exactly eq. 3.6.
    """
    mmp_a = np.asarray(mmp, dtype=np.float64)
    moisture = (
        h.wet_dry_a.value
        * (1.0 - np.exp(-h.wet_dry_b.value * mmp_a))
        * (1.0 + h.wet_dry_c.value * np.asarray(acra, dtype=np.float64))
        * (1.0 + h.drainage_beta.value * (np.asarray(drainage_df, dtype=np.float64) - 1.0))
    )
    return np.asarray(kf * (1.0 - moisture), dtype=np.float64)


def cracking_initiation(
    snp: FloatArray | float, ye4: FloatArray | float, kcia: FloatArray | float, h: Hdm4Cfg
) -> FloatArray:
    """Time to initiation of all structural cracking in years, original surfacing (eq. 3.7).

    ``ICA = Kcia * 4.21 * exp(0.14 * SNP - 17.1 * YE4 / SNP**2)``
    """
    snp_a = np.asarray(snp, dtype=np.float64)
    ye4_a = np.asarray(ye4, dtype=np.float64)
    expo = h.ica_a1.value * snp_a - h.ica_a2.value * ye4_a / snp_a**2
    return np.asarray(
        np.asarray(kcia, dtype=np.float64) * h.ica_a0.value * np.exp(expo), dtype=np.float64
    )


def cracking_increment(aca: FloatArray | float, kcpa: FloatArray | float, h: Hdm4Cfg) -> FloatArray:
    """Annual increment of ``ACA`` in percent area (eqs. 3.11-3.13).

    ``dACA = Kcpa * [ (c + ACAa**a) ** (1/a) - ACAa ]`` with ``ACAa = max(ACA, 0.5)``,
    ``c = 0.2996`` and ``a = 0.28``. For ``Kcpa = 1`` this means ``ACA**a`` grows by exactly ``c``
    every year, which the tests use as a closed-form check.
    """
    a = np.maximum(np.asarray(aca, dtype=np.float64), MIN_AREA_PCT)
    c, e = h.aca_c0.value, h.aca_exp.value
    return np.asarray(
        np.asarray(kcpa, dtype=np.float64) * ((c + a**e) ** (1.0 / e) - a), dtype=np.float64
    )


def ravelling_initiation(
    yax: FloatArray | float, kvi: FloatArray | float, h: Hdm4Cfg
) -> FloatArray:
    """Time to initiation of ravelling in years (eq. 3.30): ``IRV = Kvi * 100 * exp(-0.156 * YAX)``."""
    return np.asarray(
        np.asarray(kvi, dtype=np.float64)
        * h.irv_a.value
        * np.exp(-h.irv_b.value * np.asarray(yax, dtype=np.float64)),
        dtype=np.float64,
    )


def ravelling_increment(
    arv: FloatArray | float, yax: FloatArray | float, kvp: FloatArray | float, h: Hdm4Cfg
) -> FloatArray:
    """Annual increment of ``ARV`` in percent area (eq. 3.31, steady-state ``delta = 1``).

    ``dARV = Kvp * [ ((0.36 + 1.8 * YAX) + ARVa**0.352) ** (1/0.352) - ARVa ]``.
    """
    a = np.maximum(np.asarray(arv, dtype=np.float64), MIN_AREA_PCT)
    c = h.arv_c0.value + h.arv_c1.value * np.asarray(yax, dtype=np.float64)
    e = h.arv_exp.value
    return np.asarray(
        np.asarray(kvp, dtype=np.float64) * ((c + a**e) ** (1.0 / e) - a), dtype=np.float64
    )


def pothole_increment(
    aca: FloatArray | float,
    arv: FloatArray | float,
    drainage_df: FloatArray | float,
    mmp: FloatArray | float,
    k_area: float,
) -> FloatArray:
    """PLACEHOLDER (not HDM-4): annual growth of pothole area in percent area.

    ``dAPOT = k * (ACA + ARV) / 100 * DF * MMP / 100``: potholes grow from cracked and ravelled
    surface, faster with poor drainage and rain. Replace with the HDM-4 Volume 6 equations once
    verified (PLAN Appendix B item 5).
    """
    cracked = (np.asarray(aca, dtype=np.float64) + np.asarray(arv, dtype=np.float64)) / 100.0
    return np.asarray(
        k_area
        * cracked
        * np.asarray(drainage_df, dtype=np.float64)
        * np.asarray(mmp, dtype=np.float64)
        / 100.0,
        dtype=np.float64,
    )


def advance(
    start: FloatArray | float, years: FloatArray | float, increment, cap: float = MAX_AREA_PCT
) -> FloatArray:  # type: ignore[no-untyped-def]
    """Advance an area quantity by ``years`` using annual HDM-4 increments.

    Each analysis year adds ``increment(state_at_start_of_year)``; a fractional last year adds the
    same increment scaled linearly by the fraction. ``increment`` maps a state array to its annual
    increment array. Results are capped at ``cap`` (100 % of the carriageway).
    """
    a = np.array(
        np.broadcast_to(np.asarray(start, dtype=np.float64), np.broadcast(start, years).shape),
        dtype=np.float64,
    )
    left = np.array(np.broadcast_to(np.asarray(years, dtype=np.float64), a.shape), dtype=np.float64)
    if np.any(left < 0):
        raise ValueError("years must be >= 0")
    for _ in range(int(np.ceil(left.max(initial=0.0))) + 1):
        tau = np.minimum(left, 1.0)
        a = np.minimum(a + tau * increment(a), cap)
        left = left - tau
        if not np.any(left > 1e-12):
            break
    return a


def years_to_reach(target: FloatArray | float, increment, max_years: int = 60) -> FloatArray:  # type: ignore[no-untyped-def]
    """Years from initiation (area ``0``) until the area first reaches ``target`` (inverse of ``advance``).

    Uses the annual increments and linear interpolation inside the crossing year; ``inf`` if the
    target is not reached within ``max_years``.
    """
    tgt = np.asarray(target, dtype=np.float64)
    a = np.zeros_like(tgt)
    out = np.full_like(tgt, np.inf)
    done = tgt <= 0
    out[done] = 0.0
    for year in range(max_years):
        nxt = np.minimum(a + increment(a), MAX_AREA_PCT)
        crossing = (~done) & (nxt >= tgt)
        frac = np.where(nxt > a, (tgt - a) / np.maximum(nxt - a, 1e-12), 1.0)
        out = np.where(crossing, year + np.clip(frac, 0.0, 1.0), out)
        done = done | crossing
        a = nxt
        if done.all():
            break
    return out
