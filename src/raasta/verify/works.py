"""The works to verify, as one table with a place on the ground for each.

Works come from a stored plan of the earlier survey (``works_from_plan``), from all of its candidate works
(``works_from_interventions``) or from a contractor's list of claimed items (``works_from_claims``). Every work is
fixed by longitude/latitude, not chainage, so it can be found on a later survey whose centreline starts elsewhere.

Columns (``WORK_COLUMNS``)
--------------------------
``work_id``, ``source`` (``plan:<id>``, ``interventions``, ``claims``), ``treatment_code``, ``description``,
``unit``, ``claimed_qty``, ``amount_inr`` (may be empty), ``side`` (``L``, ``R`` or empty = either side),
``direction`` (``forward``: seen by traffic in the direction of the reference survey; ``backward``: by traffic the
other way), ``sign_type`` (may be empty), ``ref_ch_from_m``/``ref_ch_to_m`` (chainage on the reference survey),
``lon_from``, ``lat_from``, ``lon_to``, ``lat_to``, ``origin`` (what the work was made from).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from raasta.verify.config import WORK_TYPES, VerifyConfig
from raasta.verify.survey import Survey

WORK_COLUMNS = [
    "work_id",
    "source",
    "treatment_code",
    "description",
    "unit",
    "claimed_qty",
    "amount_inr",
    "side",
    "direction",
    "sign_type",
    "ref_ch_from_m",
    "ref_ch_to_m",
    "lon_from",
    "lat_from",
    "lon_to",
    "lat_to",
    "origin",
]
#: claims further than this beyond either end of the reference centreline are rejected as typing errors
CLAIM_END_SLACK_M = 50.0


def _text(v: Any) -> str | None:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    s = str(v).strip()
    return s or None


def _f(v: Any) -> float:
    return float(v)


def _number(v: Any) -> float:
    """A number as people type it in a bill: ``1,23,456``, ``Rs 5,126``, ``₹ 800``; NaN when empty or unreadable."""
    s = _text(v)
    if s is None:
        return float("nan")
    s = re.sub(r"(?i)^(rs\.?|inr|₹)\s*", "", s).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _side(v: Any) -> str | None:
    s = (_text(v) or "").upper()
    return {"L": "L", "LEFT": "L", "LHS": "L", "R": "R", "RIGHT": "R", "RHS": "R"}.get(s)


def _frame(rows: list[dict[str, Any]], survey: Survey) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=WORK_COLUMNS)
    df = pd.DataFrame(rows)
    missing_ll = df["lon_from"].isna()
    if missing_ll.any():
        ch = df.loc[missing_ll, ["ref_ch_from_m", "ref_ch_to_m"]].to_numpy(dtype=float)
        a, b = survey.lonlat_at(ch[:, 0]), survey.lonlat_at(ch[:, 1])
        df.loc[missing_ll, ["lon_from", "lat_from"]] = a
        df.loc[missing_ll, ["lon_to", "lat_to"]] = b
    for c in ("claimed_qty", "amount_inr", "ref_ch_from_m", "ref_ch_to_m"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in ("lon_from", "lat_from", "lon_to", "lat_to"):
        df[c] = df[c].astype(float)
    return df[WORK_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# from the earlier survey's own plan
# --------------------------------------------------------------------------------------------
def works_from_plan(survey: Survey, plan_id: str, vcfg: VerifyConfig | None = None) -> pd.DataFrame:
    """The works a stored plan (S15 ``plans``) selected."""
    if survey.plans is None or survey.plans.empty:
        raise ValueError(f"survey {survey.name} has no stored plans")
    hit = survey.plans[survey.plans["plan_id"] == plan_id]
    if hit.empty:
        known = ", ".join(sorted(survey.plans["plan_id"].astype(str)))
        raise KeyError(f"plan {plan_id!r} not found in {survey.name}; stored plans: {known}")
    row = hit.iloc[0]
    ids = [str(i) for i in row["selected_iv_ids"]]
    return works_from_interventions(
        survey, ids, scenario=str(row["scenario"]), vcfg=vcfg, source=f"plan:{plan_id}"
    )


def works_from_interventions(
    survey: Survey,
    iv_ids: list[str] | None = None,
    scenario: str = "standard",
    vcfg: VerifyConfig | None = None,
    source: str = "interventions",
) -> pd.DataFrame:
    """Candidate works (S14 ``interventions``) with where they are, all of them or the given ids."""
    vcfg = vcfg or VerifyConfig()
    if scenario not in survey.interventions:
        raise ValueError(f"survey {survey.name} has no {scenario} interventions")
    iv = survey.interventions[scenario]
    if iv_ids is not None:
        unknown = sorted(set(iv_ids) - set(iv["iv_id"]))
        if unknown:
            raise KeyError(f"interventions not found in {survey.name}: {', '.join(unknown)}")
        iv = iv[iv["iv_id"].isin(iv_ids)]
    segs = survey.segments.set_index("segment_id")
    findings = (
        survey.findings.set_index("finding_id") if survey.findings is not None else pd.DataFrame()
    )
    reqs = (
        survey.requirements.set_index("req_id")
        if survey.requirements is not None
        else pd.DataFrame()
    )
    obs = survey.observations.set_index("obs_id")
    drains = survey.segment_drainage

    rows: list[dict[str, Any]] = []
    for r in iv.itertuples(index=False):
        code = str(r.treatment_code)
        wt = WORK_TYPES.get(code)
        side: str | None = None
        direction = "forward"
        sign_type: str | None = wt.sign_type if wt else None
        origin = f"{r.target_type} {r.target_id}"
        if r.target_type == "segment":
            if r.target_id not in segs.index:
                raise KeyError(f"{r.iv_id}: segment {r.target_id} not in {survey.name}")
            lo, hi = (
                _f(segs.at[r.target_id, "ch_start_m"]),
                _f(segs.at[r.target_id, "ch_end_m"]),
            )
            if code == "DRAIN_CLEAR":
                d = drains[
                    (drains["segment_id"] == r.target_id) & (drains["state"] == "drain_blocked")
                ]
                blocked = sorted(set(d["side"].astype(str)))
                side = blocked[0] if len(blocked) == 1 else None
        else:
            if r.target_id not in findings.index:
                raise KeyError(f"{r.iv_id}: finding {r.target_id} not in {survey.name}")
            f = findings.loc[r.target_id]
            req = (
                reqs.loc[f["req_id"]] if _text(f["req_id"]) and f["req_id"] in reqs.index else None
            )
            o = obs.loc[f["obs_id"]] if _text(f["obs_id"]) and f["obs_id"] in obs.index else None
            if req is not None:
                lo, hi = _f(req["window_start_m"]), _f(req["window_end_m"])
                side = _side(req["side"])
                direction = str(req["direction"]) if _text(req["direction"]) else "forward"
                sign_type = _text(req["sign_type"]) or sign_type
                origin += f" ({req['rule_id']})"
            else:
                lo = hi = _f(f["chainage_m"])
            if o is not None:
                side = side or _side(o["side"])
                if code == "SIGN_REPLACE":
                    sign_type = sign_type or _text(o["sign_type"])
        unit, desc = vcfg.catalogue.get(code, (str(r.unit), code))
        rows.append(
            {
                "work_id": str(r.iv_id),
                "source": source,
                "treatment_code": code,
                "description": desc,
                "unit": str(r.unit) or unit,
                "claimed_qty": _f(r.qty),
                "amount_inr": _f(r.cost_inr),
                "side": side,
                "direction": direction,
                "sign_type": sign_type,
                "ref_ch_from_m": lo,
                "ref_ch_to_m": hi,
                "lon_from": np.nan,
                "lat_from": np.nan,
                "lon_to": np.nan,
                "lat_to": np.nan,
                "origin": origin,
            }
        )
    return _frame(rows, survey)


# --------------------------------------------------------------------------------------------
# from a contractor's claims
# --------------------------------------------------------------------------------------------
def normalise_code(v: Any) -> str:
    """``" sign install"`` -> ``SIGN_INSTALL`` (case, spaces and hyphens do not matter)."""
    return re.sub(r"[\s\-]+", "_", (_text(v) or "").upper()).strip("_")


def works_from_claims(
    claims: pd.DataFrame,
    reference: Survey,
    vcfg: VerifyConfig | None = None,
    *,
    chainage_offset_m: float = 0.0,
    allow_unknown_codes: bool = False,
) -> pd.DataFrame:
    """Claimed works (one row per item) placed on the reference survey.

    Required columns: ``work_id``, ``treatment_code``, ``qty`` and a place, either ``ch_from_m`` (with optional
    ``ch_to_m``) or ``lon_from``/``lat_from`` (with optional ``lon_to``/``lat_to``). Optional: ``side`` (L/R,
    left/right; empty = either), ``sign_type``, ``amount_inr``, ``description``, ``unit``, ``direction``
    (forward/backward). Chainages are the project's: ``chainage_offset_m`` is the project chainage at the reference
    survey's start, so the survey chainage is ``ch - chainage_offset_m``.

    Every problem in the file is reported at once (``ValueError``) rather than skipped, so a bill is never
    verified with silently dropped lines.
    """
    vcfg = vcfg or VerifyConfig()
    df = claims.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    errors: list[str] = []
    for col in ("work_id", "treatment_code", "qty"):
        if col not in df.columns:
            errors.append(f"missing column {col!r}")
    has_ch = "ch_from_m" in df.columns
    has_ll = {"lon_from", "lat_from"} <= set(df.columns)
    if not (has_ch or has_ll):
        errors.append("missing a place: give ch_from_m or lon_from and lat_from")
    if errors:
        raise ValueError("claims file: " + "; ".join(errors))

    length = reference.length_m
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, r in enumerate(df.to_dict("records")):
        line = f"row {i + 2}"  # spreadsheet row, after the header
        wid = _text(r.get("work_id"))
        if wid is None:
            errors.append(f"{line}: empty work_id")
            continue
        if wid in seen:
            errors.append(f"{line}: work_id {wid!r} repeated")
        seen.add(wid)
        code = normalise_code(r.get("treatment_code"))
        if not code:
            errors.append(f"{line} ({wid}): empty treatment_code")
        elif code not in vcfg.catalogue and code not in WORK_TYPES and not allow_unknown_codes:
            errors.append(
                f"{line} ({wid}): unknown treatment_code {code!r} (known: {', '.join(sorted(vcfg.catalogue))})"
            )
        qty = _number(r.get("qty"))
        if pd.isna(qty) or qty <= 0:
            errors.append(f"{line} ({wid}): qty must be a positive number, got {r.get('qty')!r}")
        unit_cat, desc_cat = vcfg.catalogue.get(code, (None, None))
        unit = _text(r.get("unit")) or unit_cat or ""
        if unit_cat and _text(r.get("unit")) and unit.lower() != unit_cat.lower():
            errors.append(f"{line} ({wid}): unit {unit!r} does not match {code} ({unit_cat})")
        raw_side = _text(r.get("side"))
        side = _side(raw_side)
        if raw_side and side is None and raw_side.lower() not in ("any", "both", "-", "c"):
            errors.append(f"{line} ({wid}): side must be L, R or empty, got {raw_side!r}")
        direction = (_text(r.get("direction")) or "forward").lower()
        if direction not in ("forward", "backward"):
            errors.append(f"{line} ({wid}): direction must be forward or backward")
        amount = _number(r.get("amount_inr"))
        if pd.isna(amount) and _text(r.get("amount_inr")):
            errors.append(f"{line} ({wid}): amount_inr {r.get('amount_inr')!r} is not a number")

        place: dict[str, float] = {}
        ch_from = _number(r.get("ch_from_m")) if has_ch else np.nan
        lon_from = _number(r.get("lon_from")) if has_ll else np.nan
        if pd.notna(ch_from):
            ch_to = _number(r.get("ch_to_m"))
            a = float(ch_from) - chainage_offset_m
            b = (float(ch_to) if pd.notna(ch_to) else float(ch_from)) - chainage_offset_m
            a, b = min(a, b), max(a, b)
            if a < -CLAIM_END_SLACK_M or b > length + CLAIM_END_SLACK_M:
                errors.append(
                    f"{line} ({wid}): chainage {a + chainage_offset_m:.0f}-{b + chainage_offset_m:.0f} m is "
                    f"outside the surveyed road ({chainage_offset_m:.0f}-{length + chainage_offset_m:.0f} m)"
                )
            place = {"ref_ch_from_m": a, "ref_ch_to_m": b}
            place.update(dict.fromkeys(("lon_from", "lat_from", "lon_to", "lat_to"), np.nan))
        elif pd.notna(lon_from):
            lat_from = _number(r.get("lat_from"))
            lon_to = _number(r.get("lon_to"))
            lat_to = _number(r.get("lat_to"))
            if pd.isna(lat_from) or not (-90 <= lat_from <= 90 and -180 <= lon_from <= 180):
                errors.append(f"{line} ({wid}): lon_from/lat_from is not a valid position")
                continue
            if pd.isna(lon_to) or pd.isna(lat_to):
                lon_to, lat_to = lon_from, lat_from
            ch, off, _ = reference.locate_lonlat(
                np.array([[lon_from, lat_from], [lon_to, lat_to]], dtype=float)
            )
            if float(off.max()) > vcfg.max_offset_m:
                errors.append(
                    f"{line} ({wid}): position is {float(off.max()):.0f} m from the surveyed road "
                    f"(at most {vcfg.max_offset_m:.0f} m allowed)"
                )
            # ordered along the road so the window is the same whichever end was given first
            first = 0 if ch[0] <= ch[1] else 1
            pts = [(lon_from, lat_from), (lon_to, lat_to)]
            place = {
                "ref_ch_from_m": float(min(ch)),
                "ref_ch_to_m": float(max(ch)),
                "lon_from": float(pts[first][0]),
                "lat_from": float(pts[first][1]),
                "lon_to": float(pts[1 - first][0]),
                "lat_to": float(pts[1 - first][1]),
            }
        else:
            errors.append(f"{line} ({wid}): no chainage and no position")
            continue
        rows.append(
            {
                "work_id": wid,
                "source": "claims",
                "treatment_code": code,
                "description": _text(r.get("description")) or desc_cat or code,
                "unit": unit,
                "claimed_qty": float(qty) if pd.notna(qty) else np.nan,
                "amount_inr": float(amount) if pd.notna(amount) else np.nan,
                "side": side,
                "direction": direction,
                "sign_type": _text(r.get("sign_type"))
                or (WORK_TYPES[code].sign_type if code in WORK_TYPES else None),
                **place,
                "origin": "claim",
            }
        )
    if errors:
        raise ValueError("claims file:\n  " + "\n  ".join(errors))
    return _frame(rows, reference)
