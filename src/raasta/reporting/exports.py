"""CSV exports (PLAN §8.14 F14; task E4): findings, segments and a plan's work orders.

No internal tags (``status``, ``rule_status``, ``licence_tier``, ``source``) and no raw image paths: evidence is given
as image ids, which the API serves blurred. Work-order columns follow PLAN §8.14 (close to an inspection or
non-conformance register; Rodic's own format is unknown).
"""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from raasta.db.repo import INTERNAL_KEYS, FileRepo

WORK_ORDER_COLUMNS = [
    "wo_id", "chainage_from_m", "chainage_to_m", "side", "treatment_code", "treatment_description", "qty", "unit",
    "cost_inr", "priority_rank", "finding_type", "severity_or_condition", "citation", "evidence_image_ids",
    "review_decision", "reviewer",
]  # fmt: skip
SEGMENT_COLUMNS = [
    "segment_id", "ch_start_m", "ch_end_m", "assessable", "coverage_frac", "band", "rating_irc_norm", "rating_lo",
    "rating_hi", "n_params_assessed", "cracking_pct", "ravelling_pct", "potholes_pct", "patching_pct", "edge_break_m",
    "p_below_2_12m", "drain_left", "drain_right",
]  # fmt: skip


def _cell(v: Any) -> Any:
    if isinstance(v, list | tuple):
        return ";".join(str(x) for x in v)
    if hasattr(v, "tolist") and not isinstance(v, str):
        return ";".join(str(x) for x in v.tolist())
    return v


def to_csv(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.map(_cell).to_csv(buf, index=False, float_format="%.4g", lineterminator="\n")
    return buf.getvalue()


def findings_csv(repo: FileRepo) -> str:
    f = repo.findings_table()
    cols = [c for c in f.columns if c not in INTERNAL_KEYS]
    return to_csv(f.sort_values(["chainage_m", "finding_id"])[cols])


REGISTER_COLUMNS = [
    "obs_id", "kind", "class_name", "chainage_m", "side", "lon", "lat", "segment_id", "extent_m2", "extent_lo_m2",
    "extent_hi_m2", "n_views", "confidence", "sign_type", "image_id",
]  # fmt: skip


def register_csv(repo: FileRepo) -> str:
    """The distress and asset register: every detection placed on the road (no severity grade: not produced yet)."""
    return to_csv(pd.DataFrame(repo.register(), columns=REGISTER_COLUMNS))


def segments_csv(repo: FileRepo) -> str:
    return to_csv(repo.segment_table()[SEGMENT_COLUMNS])


def work_orders_csv(
    repo: FileRepo, plan: dict[str, Any], reviews: list[dict[str, Any]] | None = None
) -> str:
    """One row per selected work, in priority order (benefit per rupee, highest first).

    ``reviews``: the session's audit entries; the latest decision on each work is shown.
    """
    scenario = plan.get("scenario") or plan.get("params", {}).get("scenario") or "standard"
    iv = repo.intervention_table(scenario)
    iv = iv[iv["iv_id"].isin(plan.get("selected_iv_ids") or [])].copy()
    lam = float(plan.get("params", {}).get("lam_safety", 1.0))
    iv["benefit"] = iv["benefit_pav_inr"] + lam * iv["benefit_safety_inr"]
    iv["ratio"] = iv["benefit"] / iv["cost_inr"].where(iv["cost_inr"] > 0)
    iv = iv.sort_values(["ratio", "iv_id"], ascending=[False, True]).reset_index(drop=True)
    desc = {t.code: t.description for t in repo.cfg.treatments.treatments}
    finds = repo.findings_table().set_index("finding_id")
    seg = repo.segment_table().set_index("segment_id")
    latest: dict[str, tuple[str, str]] = {}
    for e in reviews or []:
        p = e.get("payload", {})
        if p.get("item_type") == "plan_item":
            latest[str(p.get("item_id"))] = (str(p.get("decision")), str(e.get("actor")))
    rows = []
    for k, r in enumerate(iv.itertuples(), start=1):
        if r.target_type == "finding" and r.target_id in finds.index:
            fr = finds.loc[r.target_id]
            ftype, cond = fr["finding_type"], fr["finding_type"]
            citation = fr["citation"]
            evidence = list(fr["evidence_image_ids"])
        else:
            ftype = None
            band = seg.at[r.target_id, "band"] if r.target_id in seg.index else None
            cond = (
                f"rating {seg.at[r.target_id, 'rating_irc_norm']:.1f} ({band})"
                if isinstance(band, str)
                else None
            )
            citation = "; ".join(str(c) for c in r.citations) if len(r.citations) else None
            evidence = []
        decision, reviewer = latest.get(r.iv_id, (None, None))
        rows.append({
            "wo_id": f"WO-{k:04d}", "chainage_from_m": r.ch_from_m, "chainage_to_m": r.ch_to_m, "side": r.side,
            "treatment_code": r.treatment_code, "treatment_description": desc.get(r.treatment_code, ""), "qty": r.qty,
            "unit": r.unit, "cost_inr": r.cost_inr, "priority_rank": k, "finding_type": ftype,
            "severity_or_condition": cond, "citation": citation, "evidence_image_ids": evidence,
            "review_decision": decision, "reviewer": reviewer,
        })  # fmt: skip
    return to_csv(pd.DataFrame(rows, columns=WORK_ORDER_COLUMNS))


def sections_csv(repo: FileRepo, block_m: float = 5000.0) -> str:
    """The km-section scorecard (``reporting/sections.py``) as CSV, worst section first."""
    from raasta.reporting.sections import sections

    return to_csv(pd.DataFrame(sections(repo, block_m)))
