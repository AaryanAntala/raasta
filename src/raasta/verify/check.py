"""Verdicts: was each work done, judged from what the later survey shows against the earlier one.

Verdicts
--------
* ``done``: the later survey shows what the work should have produced.
* ``partly_done``: some of it (fewer signs or less barrier than claimed, some defects left).
* ``not_done``: the place was photographed and nothing changed, or the defect is still there.
* ``already_present``: the earlier survey already showed the result, so the survey cannot show the work was done.
* ``not_assessable``: the later survey cannot tell (not photographed, a class the detectors cannot see, signs
  without a type, the condition of an asset, a work that photos cannot show).

The engineer decides; a verdict is a proposal with its evidence photos, exactly like a finding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from raasta.verify.align import Placement, Relation, place, relative_direction
from raasta.verify.config import THING, VerifyConfig, work_type
from raasta.verify.measure import Measurement, allocate, measure, plural
from raasta.verify.survey import Survey

DONE, PARTLY, NOT_DONE, ALREADY, NA = (
    "done",
    "partly_done",
    "not_done",
    "already_present",
    "not_assessable",
)
VERDICTS = (DONE, PARTLY, NOT_DONE, ALREADY, NA)
BAD_ORDER = ("damaged", "obscured", "faded")
RESULT_COLUMNS = [
    "work_id",
    "treatment_code",
    "description",
    "unit",
    "claimed_qty",
    "amount_inr",
    "side",
    "sign_type",
    "ref_ch_from_m",
    "ref_ch_to_m",
    "ch_from_m",
    "ch_to_m",
    "verdict",
    "reason",
    "measured_qty",
    "measured_lo",
    "measured_hi",
    "measured_unit",
    "measured_count",
    "coverage",
    "baseline_qty",
    "baseline_count",
    "evidence_image_ids",
    "baseline_image_ids",
    "source",
    "origin",
]


@dataclass
class Verification:
    table: pd.DataFrame  # RESULT_COLUMNS, one row per work, in the order of the works
    summary: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------------
# verdict per kind
# --------------------------------------------------------------------------------------------
def judge(
    work: pd.Series, before: Measurement | None, after: Measurement, vcfg: VerifyConfig
) -> tuple[str, str]:
    """``(verdict, reason)`` for one work. ``before`` is the earlier survey at the same place (or None)."""
    if not after.assessable:
        return NA, after.reason or "The survey cannot tell."
    b = before if before is not None and before.assessable else None
    wt = work_type(str(work["treatment_code"]))
    if wt.kind == "count":
        return _count(work, b, after)
    if wt.kind == "condition":
        return _condition(work, b, after)
    if wt.kind == "length":
        return _length(work, b, after, vcfg)
    if wt.kind == "remaining":
        return _remaining(work, b, after, vcfg)
    if wt.kind == "surface":
        return _surface(b, after, vcfg)
    if wt.kind == "drain":
        return _drain(b, after)
    return NA, wt.reason or "This item cannot be checked from road photos."


def _what(work: pd.Series) -> str:
    wt = work_type(str(work["treatment_code"]))
    thing = THING.get(wt.cls or "", "item")
    st = work.get("sign_type")
    return f"{st.replace('_', ' ')} {thing}" if isinstance(st, str) and st else thing


def _count(work: pd.Series, b: Measurement | None, a: Measurement) -> tuple[str, str]:
    need = max(1, math.ceil(float(work["claimed_qty"]) - 1e-9))
    n = int(a.count or 0)
    what = _what(work)
    earlier = f" (earlier survey: {b.count})" if b is not None else ""
    if b is not None and int(b.count or 0) >= need and n >= need:
        return ALREADY, (
            f"{plural(n, what)} seen, but the earlier survey already showed {b.count}: the survey cannot show "
            "that new ones were put up."
        )
    if n >= need:
        return DONE, f"{n} of {need} seen{earlier}."
    if n == 0:
        return NOT_DONE, f"No {what} seen (claimed {need})."
    if b is not None and n <= int(b.count or 0):
        return (
            NOT_DONE,
            f"{n} seen, no more than the {b.count} of the earlier survey (claimed {need}).",
        )
    return PARTLY, f"{n} of {need} seen{earlier}."


def _condition(work: pd.Series, b: Measurement | None, a: Measurement) -> tuple[str, str]:
    what = _what(work)
    if not a.count:
        return NOT_DONE, f"No {what} seen where the repaired or replaced one should be."
    known = [c for c in a.detail.get("conditions", []) if c]
    if not known:
        return NA, f"A {what} is there, but its condition cannot be judged from the photos yet."
    bad = [c for c in BAD_ORDER if c in known]
    b_known = [c for c in (b.detail.get("conditions", []) if b else []) if c]
    if not bad and b_known and all(c == "ok" for c in b_known):
        return ALREADY, f"The {what} was already in good condition in the earlier survey."
    if bad:
        return NOT_DONE, f"The {what} is still {bad[0]}."
    return DONE, f"The {what} is in good condition now."


def _cov_note(cov: float | None) -> str:
    return f"; {cov:.0%} of the stretch was photographed" if cov is not None and cov < 0.995 else ""


def _length(
    work: pd.Series, b: Measurement | None, a: Measurement, vcfg: VerifyConfig
) -> tuple[str, str]:
    claimed = float(work["claimed_qty"])
    lo, hi = float(a.lo or 0.0), float(a.hi or 0.0)
    target = claimed * float(a.coverage or 0.0) * vcfg.length_done_share
    seen = f"{lo:.0f}-{hi:.0f} m of crash barrier seen of {claimed:.0f} m claimed{_cov_note(a.coverage)}"
    if b is not None:
        b_lo, b_hi = float(b.lo or 0.0), float(b.hi or 0.0)
        b_target = claimed * float(b.coverage or 0.0) * vcfg.length_done_share
        if b_lo >= b_target and lo >= target:
            return (
                ALREADY,
                f"{seen}, but the earlier survey already showed {b_lo:.0f}-{b_hi:.0f} m.",
            )
    if lo >= target:
        return DONE, f"{seen}."
    if hi <= 0:
        return NOT_DONE, f"No crash barrier seen along the stretch (claimed {claimed:.0f} m)."
    if b is not None and lo <= float(b.lo or 0.0) + 1e-6 and hi <= float(b.hi or 0.0) + 1e-6:
        return NOT_DONE, f"{seen}: no more than the earlier survey showed."
    return PARTLY, f"{seen}."


def _remaining(
    work: pd.Series, b: Measurement | None, a: Measurement, vcfg: VerifyConfig
) -> tuple[str, str]:
    code = str(work["treatment_code"])
    thing = THING[work_type(code).cls or ""]
    unit = a.unit or ""
    left, n = float(a.qty or 0.0), int(a.count or 0)
    caveat = (
        " Markings that are missing altogether are not detected."
        if code == "MARKING_REPAINT"
        else ""
    )
    if b is not None and int(b.count or 0) == 0 and n == 0:
        return ALREADY, f"The earlier survey already showed no {thing}s here.{caveat}"
    if n == 0:
        return DONE, f"No {thing}s seen any more.{caveat}"
    if b is not None and float(b.qty or 0.0) > 0:
        ref, ref_txt = float(b.qty or 0.0), f"{b.qty:g} {unit} in the earlier survey"
    else:
        ref, ref_txt = float(work["claimed_qty"]), f"{float(work['claimed_qty']):g} {unit} claimed"
    share = left / ref if ref > 0 else math.inf
    left_txt = f"{plural(n, thing)} ({left:g} {unit}) still seen, against {ref_txt}"
    if share <= vcfg.residual_share.get(code, 0.0):
        return DONE, f"Only {left_txt}.{caveat}"
    if share >= vcfg.remaining_not_done_share:
        return NOT_DONE, f"{left_txt}."
    return PARTLY, f"{left_txt}."


def _surface(b: Measurement | None, a: Measurement, vcfg: VerifyConfig) -> tuple[str, str]:
    clean = vcfg.clean_cracking_pct
    crack = f"cracking {a.qty:.1f} % (range {a.lo:.1f}-{a.hi:.1f} %)"
    earlier = f", against {b.qty:.1f} % in the earlier survey" if b is not None else ""
    if b is not None and float(b.hi or 0.0) <= clean:
        return NA, (
            f"The surface showed only {b.qty:.1f} % cracking before the works, too little to tell a new surface "
            "from the old one."
        )
    pot = a.detail.get("potholes_pct")
    potholes_left = pot is not None and pot > 0
    if float(a.hi or 0.0) <= clean:
        if potholes_left:
            return PARTLY, f"Now {crack}{earlier}, but potholes ({pot:.2f} %) remain."
        return DONE, f"Now {crack}{earlier}."
    if b is not None and float(a.hi or 0.0) < float(b.lo or 0.0):
        return PARTLY, f"Now {crack}{earlier}: less cracking, but it has not gone."
    return NOT_DONE, f"Now {crack}{earlier}: no clear change."


def _drain(b: Measurement | None, a: Measurement) -> tuple[str, str]:
    states: dict[str, str] = a.detail.get("states", {})
    name = {"L": "left", "R": "right"}
    blocked = [name[s] for s, v in states.items() if v == "blocked"]
    clear = [name[s] for s, v in states.items() if v == "clear"]
    unknown = [name[s] for s, v in states.items() if v == "unknown"]
    if blocked and clear:
        return (
            PARTLY,
            f"Clear on the {' and '.join(clear)} side, still blocked on the {' and '.join(blocked)} side.",
        )
    if blocked:
        return NOT_DONE, f"Still blocked on the {' and '.join(blocked)} side."
    if unknown:
        return (
            NA,
            f"Clear on the {' and '.join(clear)} side; the {' and '.join(unknown)} side cannot be seen.",
        )
    b_states: dict[str, str] = b.detail.get("states", {}) if b is not None else {}
    if b_states and all(b_states.get(s) == "clear" for s in states):
        return ALREADY, "The drain was already clear in the earlier survey."
    return DONE, "The drain is clear."


# --------------------------------------------------------------------------------------------
# all works
# --------------------------------------------------------------------------------------------
def _relation_warning(rel: Relation, survey: Survey) -> str | None:
    if rel == "opposite":
        return f"Survey {survey.name} drove the road in the opposite direction; no work can be compared."
    if rel == "no_overlap":
        return f"Survey {survey.name} does not follow the road of the works."
    return None


def verify_works(
    works: pd.DataFrame,
    reference: Survey,
    after: Survey,
    vcfg: VerifyConfig | None = None,
    *,
    baseline: bool = True,
) -> Verification:
    """Verify ``works`` (placed on ``reference``, see ``works``) against the later survey ``after``.

    With ``baseline`` (default) the reference survey is also measured at each place, as the "before" state; it
    is skipped when the reference *is* the later survey (claims placed on the later survey's own chainage).
    """
    vcfg = vcfg or VerifyConfig()
    warnings: list[str] = []
    rel_after = relative_direction(reference, after, vcfg)
    w = _relation_warning(rel_after, after)
    if w:
        warnings.append(w)
    use_before = baseline and reference is not after
    if (
        use_before
        and reference.captured_to is not None
        and after.captured_from is not None
        and after.captured_from <= reference.captured_to
    ):
        warnings.append(
            f"The later survey starts on {after.captured_from:%d %b %Y}, not after the earlier survey "
            f"(which ends on {reference.captured_to:%d %b %Y}): a 'done' verdict may describe the road before the works."
        )

    at_after = place(works, after, vcfg)
    at_before: list[Placement | None] = (
        list(place(works, reference, vcfg)) if use_before else [None] * len(works)
    )
    ms_after: list[Measurement | None] = []
    ms_before: list[Measurement | None] = []
    for i, (_, work) in enumerate(works.iterrows()):
        ms_after.append(measure(work, at_after[i], after, rel_after, vcfg))
        pb = at_before[i]
        ms_before.append(measure(work, pb, reference, "same", vcfg) if pb is not None else None)
    allocate(works, ms_after, vcfg)
    allocate(works, ms_before, vcfg)
    warnings += _overlapping_lengths(works, ms_after)
    camera_change = (
        use_before
        and not vcfg.compare_across_cameras
        and reference.camera is not None
        and after.camera is not None
        and reference.camera != after.camera
    )
    if use_before and (reference.camera is None or after.camera is None):
        warnings.append(
            "The camera of one survey is not recorded: cracks, potholes and markings are compared as if both "
            "surveys used the same camera."
        )

    rows: list[dict[str, Any]] = []
    n_camera = 0
    for i, (_, work) in enumerate(works.iterrows()):
        a, b = ms_after[i], ms_before[i]
        assert a is not None
        kind = work_type(str(work["treatment_code"])).kind
        if camera_change and kind in DISTRESS_KINDS and a.assessable:
            n_camera += 1
            a = Measurement(
                False,
                f"The two surveys used different cameras ({reference.camera}; {after.camera}): cracks, potholes "
                "and faded markings seen by one cannot be compared with the other. Survey again with the same camera.",
                window=a.window,
                coverage=a.coverage,
                evidence=a.evidence,
            )
        verdict, reason = judge(work, b, a, vcfg)
        shared = int(a.detail.get("shared", 0))
        if shared and verdict in (PARTLY, NOT_DONE):
            reason += f" {plural(shared, 'more')} seen here {'is' if shared == 1 else 'are'} counted for other works."
        if verdict in (DONE, PARTLY) and kind in ("count", "length") and _saw_none(b):
            reason += (
                " The earlier survey saw none here: check its photos first, because something it missed looks "
                "the same as new work."
            )
        rows.append(
            {
                **{k: work.get(k) for k in RESULT_COLUMNS if k in works.columns},
                "ch_from_m": a.window[0]
                if a.window
                else (at_after[i].ch_from_m if at_after[i].on_road else None),
                "ch_to_m": a.window[1]
                if a.window
                else (at_after[i].ch_to_m if at_after[i].on_road else None),
                "verdict": verdict,
                "reason": reason,
                "measured_qty": a.qty,
                "measured_lo": a.lo,
                "measured_hi": a.hi,
                "measured_unit": a.unit,
                "measured_count": a.count,
                "coverage": None if a.coverage is None else round(a.coverage, 3),
                "baseline_qty": b.qty if b is not None and b.assessable else None,
                "baseline_count": b.count if b is not None and b.assessable else None,
                "evidence_image_ids": a.evidence,
                "baseline_image_ids": b.evidence if b is not None else [],
            }
        )
    off = sum(1 for p in at_after if not p.on_road)
    if off and rel_after == "same":
        warnings.append(f"{plural(off, 'work')} lie off the road the later survey followed.")
    if n_camera:
        warnings.append(
            f"Different cameras ({reference.camera}; {after.camera}): {plural(n_camera, 'work')} on cracks, "
            "potholes or markings were not judged."
        )
    table = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    return Verification(table, summarise(table, reference, after, rel_after), warnings)


#: works judged from distress the detectors measure, whose amount depends on the camera
DISTRESS_KINDS = ("surface", "remaining")


def _saw_none(b: Measurement | None) -> bool:
    """The earlier survey looked at the place and found nothing (no assets counted, no barrier seen)."""
    if b is None or not b.assessable:
        return False
    return (b.count or 0) == 0 and float(b.hi or 0.0) <= 0.0


def _overlapping_lengths(works: pd.DataFrame, ms: list[Measurement | None]) -> list[str]:
    """Barrier works on the same side whose stretches overlap: the same metres would confirm both."""
    spans = []
    for i, (_, w) in enumerate(works.iterrows()):
        m = ms[i]
        if work_type(str(w["treatment_code"])).kind == "length" and m is not None and m.window:
            side = w.get("side") if w.get("side") in ("L", "R") else None
            spans.append((side, m.window[0], m.window[1], str(w["work_id"])))
    out = []
    for j, (s1, a1, b1, id1) in enumerate(spans):
        for s2, a2, b2, id2 in spans[j + 1 :]:
            same_side = s1 is None or s2 is None or s1 == s2
            if same_side and min(b1, b2) - max(a1, a2) > 1.0:
                out.append(
                    f"Barrier works {id1} and {id2} overlap by {min(b1, b2) - max(a1, a2):.0f} m on the same side: "
                    "the same barrier is counted for both."
                )
    return out


def summarise(
    table: pd.DataFrame, reference: Survey, after: Survey, rel: Relation
) -> dict[str, Any]:
    counts = {v: int((table["verdict"] == v).sum()) for v in VERDICTS}
    amounts = {
        v: round(
            float(pd.to_numeric(table.loc[table["verdict"] == v, "amount_inr"]).fillna(0).sum()), 2
        )
        for v in VERDICTS
    }
    by_code: dict[str, dict[str, int]] = {}
    for code, g in table.groupby("treatment_code", sort=True):
        by_code[str(code)] = {str(k): int(n) for k, n in g["verdict"].value_counts().items()}

    def when(t: pd.Timestamp | None) -> str | None:
        return None if t is None else t.isoformat()

    return {
        "works": len(table),
        "works_without_amount": int(pd.to_numeric(table["amount_inr"]).isna().sum()),
        "by_verdict": counts,
        "amount_inr_by_verdict": amounts,
        "by_treatment": by_code,
        "reference": {
            "survey": reference.name,
            "captured_from": when(reference.captured_from),
            "captured_to": when(reference.captured_to),
        },
        "later": {
            "survey": after.name,
            "captured_from": when(after.captured_from),
            "captured_to": when(after.captured_to),
        },
        "direction": rel,
    }
