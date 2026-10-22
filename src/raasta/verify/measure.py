"""What a survey shows at the place of one work.

``measure`` is applied to the later survey and, when there is one, to the earlier survey at the same place, so
the verdict can compare like with like. It never decides a verdict; ``judge`` does.

Kinds of measurement (``config.WORK_TYPES``)
--------------------------------------------
* ``count``: assets of the class (and sign type) within the window plus the matching tolerance, on the work's side.
* ``condition``: the same assets and the conditions the crop classifier gave them (empty when it has no weights).
  Signs and delineators are then shared out by ``allocate``: each one is credited to one work only, at most as
  many as the work claims, nearest first, so one sign cannot confirm two claims.
* ``length``: metres of crash barrier along the window. Barrier observations closer than ``barrier_max_gap_m``
  are one rail. ``lo`` pads each rail by half a barrier unit, ``hi`` by half the gap: the rail is at least ``lo``
  and at most ``hi`` metres long inside the window. ``qty`` is ``lo``.
* ``remaining``: what is left of the defect the work removes (faded markings and edge break in metres, potholes in
  square metres as in S14).
* ``surface``: cracking per cent of the segments under the window, weighted by overlap (S08 values and ranges).
* ``drain``: drain state of each side of the segments under the window (S09).

A window counts as photographed with the S13 rule (images see the road from ``z_min_m`` to ``z_max_m`` ahead). Less
than ``min_coverage`` of it photographed, or a detector class the survey cannot see, makes the measurement not
assessable: a work is never called "not done" where the survey could not have seen it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from raasta.verify.align import Placement, Relation
from raasta.verify.config import THING, VerifyConfig, work_type
from raasta.verify.survey import Survey, coverage

SIDES = ("L", "R")


@dataclass
class Measurement:
    assessable: bool
    reason: str | None = None  # why it is not assessable
    qty: float | None = None
    lo: float | None = None
    hi: float | None = None
    unit: str | None = None
    count: int | None = None
    coverage: float | None = None
    window: tuple[float, float] | None = None  # chainage range on this survey that was examined
    detail: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)


def _f(v: Any) -> float:
    return float(v)


def _na(reason: str, **kw: Any) -> Measurement:
    return Measurement(False, reason, **kw)


def plural(n: int | float, word: str) -> str:
    return f"{n:g} {word}" if n == 1 else f"{n:g} {word}s"


def measure(
    work: pd.Series, at: Placement, survey: Survey, relation: Relation, vcfg: VerifyConfig
) -> Measurement:
    wt = work_type(str(work["treatment_code"]))
    if relation == "no_overlap":
        return _na("The survey does not follow this road.")
    if relation == "opposite":
        return _na(
            "The survey drove this road the other way, so sides and signs cannot be compared; survey it again "
            "in the direction of the works."
        )
    if not at.on_road:
        return _na(f"This place is {at.offset_m:.0f} m from the road the survey followed.")
    if wt.kind == "unchecked":
        return _na(wt.reason or "This item cannot be checked from road photos.")
    if wt.cls is not None and wt.cls in survey.blind:
        return _na(f"The detectors cannot see {THING[wt.cls]}s in this survey.")
    lo, hi = at.ch_from_m, at.ch_to_m
    if wt.kind in ("count", "condition"):
        return _assets(work, lo, hi, survey, vcfg, wt.kind)
    if wt.kind == "length":
        return _length(work, lo, hi, survey, vcfg)
    if wt.kind == "remaining":
        return _remaining(work, lo, hi, survey, vcfg)
    if wt.kind == "surface":
        return _surface(lo, hi, survey, vcfg)
    return _drain(work, lo, hi, survey, vcfg)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def _direction(work: pd.Series) -> str:
    d = work.get("direction")
    return "backward" if d == "backward" else "forward"


def _side(work: pd.Series) -> str | None:
    s = work.get("side")
    return s if s in SIDES else None


def _coverage(work: pd.Series, lo: float, hi: float, survey: Survey, vcfg: VerifyConfig) -> float:
    intervals = survey.imaged_with(vcfg.z_min_m, vcfg.z_max_m)[_direction(work)]
    return coverage(lo, hi, intervals)


def _not_photographed(cov: float, vcfg: VerifyConfig, lo: float, hi: float) -> Measurement:
    return _na(
        f"Only {cov:.0%} of the place was photographed in this survey (at least {vcfg.min_coverage:.0%} is needed).",
        coverage=cov,
        window=(lo, hi),
    )


def _candidates(work: pd.Series, cls: str, lo: float, hi: float, survey: Survey) -> pd.DataFrame:
    o = survey.observations
    c = o[(o["class_name"] == cls) & (o["chainage_m"] >= lo) & (o["chainage_m"] <= hi)]
    side = _side(work)
    if side is not None:
        c = c[c["side"] == side]
    return c.sort_values(["chainage_m", "obs_id"])


def _best_images(c: pd.DataFrame, n: int) -> list[str]:
    ranked = c.sort_values(["mean_score", "obs_id"], ascending=[False, True])
    return list(dict.fromkeys(ranked["best_image_id"].astype(str)))[:n]


def window_images(
    work: pd.Series, lo: float, hi: float, survey: Survey, vcfg: VerifyConfig
) -> list[str]:
    """Up to ``evidence_images`` photos that look at the middle of the window (first, middle and last)."""
    mid = (lo + hi) / 2
    q = survey.images_qc
    k = q[q["keep"].astype(bool) & q["chainage_m"].notna()]
    ch = k["chainage_m"].astype(float)
    if _direction(work) == "forward":
        near = k[(ch + vcfg.z_min_m <= mid) & (ch + vcfg.z_max_m >= mid)]
    else:
        near = k[(ch - vcfg.z_max_m <= mid) & (ch - vcfg.z_min_m >= mid)]
    if near.empty:
        return []
    near = near.sort_values("chainage_m")
    idx = sorted({0, len(near) // 2, len(near) - 1})[: vcfg.evidence_images]
    return [str(near["image_id"].iloc[i]) for i in idx]


# --------------------------------------------------------------------------------------------
# kinds
# --------------------------------------------------------------------------------------------
def _assets(
    work: pd.Series, lo: float, hi: float, survey: Survey, vcfg: VerifyConfig, kind: str
) -> Measurement:
    wt = work_type(str(work["treatment_code"]))
    assert wt.cls is not None
    cov = _coverage(work, lo, hi, survey, vcfg)
    if cov < vcfg.min_coverage:
        return _not_photographed(cov, vcfg, lo, hi)
    tol = vcfg.tolerance_m
    cand = _candidates(work, wt.cls, lo - tol, hi + tol, survey)
    sign_type = work.get("sign_type")
    if wt.cls == "traffic_sign" and isinstance(sign_type, str) and sign_type:
        if not survey.sign_types_known:
            if not cand.empty:
                return _na(
                    f"{plural(len(cand), 'sign')} stand here, but this survey's signs carry no type, so a "
                    f"{sign_type.replace('_', ' ')} sign cannot be told apart.",
                    coverage=cov,
                    window=(lo, hi),
                    evidence=_best_images(cand, vcfg.evidence_images),
                )
        else:
            cand = cand[cand["sign_type"] == sign_type]
    # nearest the window first: the order in which ``allocate`` hands them out
    mid = (lo + hi) / 2
    cand = cand.assign(_d=(cand["chainage_m"] - mid).abs()).sort_values(
        ["_d", "mean_score", "obs_id"], ascending=[True, False, True]
    )
    detail: dict[str, Any] = {
        "cands": [
            {
                "obs_id": str(r.obs_id),
                "condition": r.condition if isinstance(r.condition, str) else None,
                "image": str(r.best_image_id),
                "score": _f(r.mean_score),
            }
            for r in cand.itertuples(index=False)
        ],
        "window_images": window_images(work, lo, hi, survey, vcfg),
    }
    m = Measurement(True, coverage=cov, window=(lo, hi), detail=detail)
    if kind == "count":
        m.unit = "each"
    _settle(m, detail["cands"], kind, vcfg)
    return m


def _settle(m: Measurement, cands: list[dict[str, Any]], kind: str, vcfg: VerifyConfig) -> None:
    """Fill a count or condition measurement from the assets it is credited with."""
    m.count = len(cands)
    m.detail["obs_ids"] = [c["obs_id"] for c in cands]
    if kind == "condition":
        m.detail["conditions"] = [c["condition"] for c in cands]
    else:
        m.qty = m.lo = m.hi = float(len(cands))
    ranked = sorted(cands, key=lambda c: (-c["score"], c["obs_id"]))
    m.evidence = list(dict.fromkeys(c["image"] for c in ranked))[: vcfg.evidence_images] or list(
        m.detail.get("window_images", [])
    )


#: classes of separate objects one of which can answer only one work (a barrier is a length, not an object)
DISCRETE = ("traffic_sign", "delineator")


def allocate(works: pd.DataFrame, ms: list[Measurement | None], vcfg: VerifyConfig) -> None:
    """Credit each sign or delineator to one work only, so two claims cannot both be confirmed by one sign.

    Works asking for a sign type go first (an untyped claim must not take the only curve sign a typed one
    needs), then narrower windows, then the order of the list. A work takes at most what it claims, nearest
    first; what it finds already taken is recorded as ``detail["shared"]``.
    """
    order = []
    for i, (_, w) in enumerate(works.iterrows()):
        m = ms[i]
        wt = work_type(str(w["treatment_code"]))
        if (
            m is None
            or not m.assessable
            or wt.kind not in ("count", "condition")
            or wt.cls not in DISCRETE
        ):
            continue
        typed = isinstance(w.get("sign_type"), str) and bool(w.get("sign_type"))
        width = (m.window[1] - m.window[0]) if m.window else 0.0
        order.append((not typed, width, i))
    taken: set[str] = set()
    for _, _, i in sorted(order):
        m = ms[i]
        assert m is not None
        w = works.iloc[i]
        kind = work_type(str(w["treatment_code"])).kind
        need = max(1, math.ceil(float(w["claimed_qty"]) - 1e-9))
        free = [c for c in m.detail["cands"] if c["obs_id"] not in taken]
        mine = free[:need]
        taken.update(c["obs_id"] for c in mine)
        m.detail["shared"] = len(m.detail["cands"]) - len(free)
        _settle(m, mine, kind, vcfg)


def _clip(a: float, b: float, lo: float, hi: float) -> float:
    return max(0.0, min(b, hi) - max(a, lo))


def rails(chainages: np.ndarray, max_gap: float) -> list[tuple[float, float]]:
    """Runs of observations no more than ``max_gap`` apart: ``[(first, last), ...]`` in chainage order."""
    c = np.sort(np.asarray(chainages, dtype=float))
    if len(c) == 0:
        return []
    out: list[tuple[float, float]] = []
    start = prev = float(c[0])
    for x in c[1:]:
        x = float(x)
        if x - prev > max_gap:
            out.append((start, prev))
            start = x
        prev = x
    out.append((start, prev))
    return out


def _length(
    work: pd.Series, lo: float, hi: float, survey: Survey, vcfg: VerifyConfig
) -> Measurement:
    claimed = float(work["claimed_qty"])
    if hi - lo < 1e-6:  # a claim given at one chainage: the claimed length centred on it
        lo, hi = lo - claimed / 2, hi + claimed / 2
    cov = _coverage(work, lo, hi, survey, vcfg)
    if cov < vcfg.min_coverage:
        return _not_photographed(cov, vcfg, lo, hi)
    gap = vcfg.barrier_max_gap_m
    cand = _candidates(work, "crash_barrier", lo - gap, hi + gap, survey)
    pad_lo = min(vcfg.barrier_unit_m, gap) / 2
    pad_hi = gap / 2
    runs = rails(cand["chainage_m"].to_numpy(dtype=float), gap)
    seen_lo = sum(_clip(a - pad_lo, b + pad_lo, lo, hi) for a, b in runs)
    seen_hi = sum(_clip(a - pad_hi, b + pad_hi, lo, hi) for a, b in runs)
    inside = cand[(cand["chainage_m"] >= lo - pad_hi) & (cand["chainage_m"] <= hi + pad_hi)]
    evidence = (
        _best_images(inside, vcfg.evidence_images)
        if len(inside)
        else window_images(work, lo, hi, survey, vcfg)
    )
    return Measurement(
        True,
        qty=seen_lo,
        lo=seen_lo,
        hi=seen_hi,
        unit="m",
        count=len(inside),
        coverage=cov,
        window=(lo, hi),
        detail={
            "rails": [(round(a, 1), round(b, 1)) for a, b in runs],
            "obs_ids": inside["obs_id"].astype(str).tolist(),
        },
        evidence=evidence,
    )


def _remaining(
    work: pd.Series, lo: float, hi: float, survey: Survey, vcfg: VerifyConfig
) -> Measurement:
    wt = work_type(str(work["treatment_code"]))
    assert wt.cls is not None
    if hi - lo < 1e-6:
        lo, hi = lo - vcfg.tolerance_m, hi + vcfg.tolerance_m
    cov = _coverage(work, lo, hi, survey, vcfg)
    if cov < vcfg.min_coverage:
        return _not_photographed(cov, vcfg, lo, hi)
    cand = _candidates(work, wt.cls, lo, hi, survey)
    if wt.cls == "pothole":
        f, box = vcfg.pothole_ellipse_factor, vcfg.default_pothole_box_m2

        def area(col: str) -> float:
            # a pothole seen but without a usable area (none, or 0 when its outline could not be projected) is
            # one box, not nothing: otherwise a pothole still there reads as patched
            return float(
                sum(box if pd.isna(e) or float(e) <= 0 else float(e) / f for e in cand[col])
            )

        qty, q_lo, q_hi, unit = area("extent_m2"), area("extent_lo_m2"), area("extent_hi_m2"), "m2"
    else:
        qty = float(cand["along_m"].astype(float).fillna(vcfg.default_marking_piece_m).sum())
        q_lo = q_hi = qty
        unit = "m"
    evidence = (
        _best_images(cand, vcfg.evidence_images)
        if len(cand)
        else window_images(work, lo, hi, survey, vcfg)
    )
    return Measurement(
        True,
        qty=qty,
        lo=q_lo,
        hi=q_hi,
        unit=unit,
        count=len(cand),
        coverage=cov,
        window=(lo, hi),
        detail={"obs_ids": cand["obs_id"].astype(str).tolist()},
        evidence=evidence,
    )


def _under(lo: float, hi: float, survey: Survey) -> tuple[pd.DataFrame, float]:
    """Segments under the window with their overlap (``w``), and the window length used as denominator."""
    s = survey.segments
    if hi - lo < 1e-6:  # a point: the segment that contains it
        hit = s[(s["ch_start_m"] <= lo) & (lo < s["ch_end_m"])]
        if hit.empty and len(s) and abs(lo - float(s["ch_end_m"].max())) < 1e-6:
            hit = s[s["ch_end_m"] == s["ch_end_m"].max()]
        hit = hit.assign(w=(hit["ch_end_m"] - hit["ch_start_m"]).astype(float))
        return hit, float(hit["w"].sum()) if len(hit) else 0.0
    w = (np.minimum(s["ch_end_m"], hi) - np.maximum(s["ch_start_m"], lo)).astype(float)
    hit = s.assign(w=w)
    return hit[hit["w"] > 1e-6], hi - lo


def _surface(lo: float, hi: float, survey: Survey, vcfg: VerifyConfig) -> Measurement:
    segs, span = _under(lo, hi, survey)
    if segs.empty or span <= 0:
        return _na("The survey has no road segments at this place.", window=(lo, hi))
    d = segs.merge(survey.segment_distress, on="segment_id", how="left")
    good = d[d["assessable"].astype(bool) & d["cracking_pct"].notna()]
    cov = float(good["w"].sum()) / span
    if cov < vcfg.min_coverage:
        if d["assessable"].astype(bool).any() and good.empty:
            return _na(
                "Cracking cannot be judged from this survey's photos.",
                coverage=cov,
                window=(lo, hi),
            )
        return _not_photographed(cov, vcfg, lo, hi)
    w = good["w"].to_numpy(dtype=float)

    def avg(col: str) -> float:
        return float(np.average(good[col].to_numpy(dtype=float), weights=w))

    pot = good[good["potholes_pct"].notna()]
    potholes = (
        float(
            np.average(
                pot["potholes_pct"].to_numpy(dtype=float), weights=pot["w"].to_numpy(dtype=float)
            )
        )
        if len(pot)
        else None
    )
    work = pd.Series({"direction": "forward"})
    return Measurement(
        True,
        qty=avg("cracking_pct"),
        lo=avg("cracking_lo"),
        hi=avg("cracking_hi"),
        unit="% cracked",
        coverage=cov,
        window=(lo, hi),
        detail={"potholes_pct": potholes, "segment_ids": good["segment_id"].astype(str).tolist()},
        evidence=window_images(work, lo, hi, survey, vcfg),
    )


def _drain(
    work: pd.Series, lo: float, hi: float, survey: Survey, vcfg: VerifyConfig
) -> Measurement:
    segs, _ = _under(lo, hi, survey)
    if segs.empty:
        return _na("The survey has no road segments at this place.", window=(lo, hi))
    ids = set(segs["segment_id"])
    dr = survey.segment_drainage
    dr = dr[dr["segment_id"].isin(ids)]
    one_side = _side(work)
    sides: list[str] = [one_side] if one_side else list(SIDES)
    states: dict[str, str] = {}
    for side in sides:
        rows = dr[dr["side"] == side]
        st = set(rows["state"].astype(str))
        if "drain_blocked" in st:
            states[side] = "blocked"
        elif (
            st == {"drain_clear"} and set(rows["segment_id"]) == ids
        ):  # clear under the whole window
            states[side] = "clear"
        else:
            states[side] = "unknown"
    if all(v == "unknown" for v in states.values()):
        return _na("The drain cannot be seen in this survey's photos.", window=(lo, hi))
    return Measurement(
        True,
        coverage=None,
        window=(lo, hi),
        detail={"states": states},
        evidence=window_images(work, lo, hi, survey, vcfg),
    )
