"""Candidate works with cost, benefit, cost of waiting and exclusions (PLAN §8.9; task D10).

Pavement treatments (one per segment at most: they share a group) are generated from the IRC:82
rating, drainage clearing from blocked drains, and asset works from compliance findings.

Applicability (IRC:82-2015 §5.3, §8.2.4, Table 9.1)
* ``CRACK_SEAL`` / ``MICRO_SURF``: preventive, only while the rating is above 2.0 (Good);
* ``POTHOLE_PATCH``: any potholes (existence-only potholes get a default patch size);
* ``RENEWAL_BC_30_40``: rating 2.0 or below; ``INVESTIGATE_STRENGTHEN``: rating 1.0 (Poor);
* ``EDGE_REPAIR`` is not generated: edge break is not a rated parameter, so no benefit is modelled.

A renewal or strengthening on a segment makes a marking repaint there redundant: the two conflict
(``conflicts_with``) and the renewal is credited with the repaint's safety benefit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from raasta.core.config import Config
from raasta.core.contracts import columns
from raasta.economics import pavement as pav
from raasta.economics import safety
from raasta.forecast.inputs import build_inputs

FloatArray = np.ndarray
PAVEMENT_CODES = (
    "CRACK_SEAL",
    "MICRO_SURF",
    "POTHOLE_PATCH",
    "RENEWAL_BC_30_40",
    "INVESTIGATE_STRENGTHEN",
)
BAD_ASSET_STATES = ("damaged", "faded")
SEG_ID = "segment_id"


@dataclass
class Item:
    """One candidate before ids are assigned."""

    code: str
    target_type: str
    target_id: str
    qty: float
    group_id: str | None = None
    must_do: bool = False
    rating_now: float | None = None
    benefit_pav: tuple[float, float, float] = (0.0, 0.0, 0.0)
    benefit_saf: tuple[float, float, float] = (0.0, 0.0, 0.0)
    delay: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    trigger: int | None = None
    rationale: str = ""
    citations: list[str] = field(default_factory=list)
    seg_index: int | None = None
    chainage: float | None = None
    conflicts: list[int] = field(default_factory=list)  # indices into the item list


def _rate(cfg: Config, code: str) -> float:
    t = next(x for x in cfg.treatments.treatments if x.code == code)
    return float(cfg.costs.items[t.cost_item].rate_inr.value)


def _segment_table(distress: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    seg = pd.DataFrame(segments)[[SEG_ID, "ch_start_m", "ch_end_m", "area_m2"]]
    d = distress.merge(seg, on=SEG_ID, how="inner")
    d = d[d["rating_irc_norm"].notna()].reset_index(drop=True)
    d["length_m"] = d["ch_end_m"] - d["ch_start_m"]
    d["rating_now"] = d["rating_irc_norm"].round(1)
    return d


def _pothole_box_area(obs: pd.DataFrame, s0: float, s1: float, cfg: Config) -> tuple[float, int]:
    ellipse = cfg.pipeline.projection.pothole_ellipse_factor
    default = cfg.treatments.quantities.default_pothole_box_m2.value
    p = obs[
        (obs["class_name"] == "pothole")
        & (obs["chainage_m"] >= round(s0, 3))
        & (obs["chainage_m"] < round(s1, 3))
    ]
    area = sum(default if pd.isna(e) else e / ellipse for e in p["extent_m2"])
    return float(area), len(p)


def _feature_info(features: pd.DataFrame) -> dict[str, tuple[str, float, float, bool]]:
    out: dict[str, tuple[str, float, float, bool]] = {}
    for f in features.itertuples(index=False):
        attrs = json.loads(f.attrs)
        out[f.feature_id] = (
            str(f.type),
            float(f.ch_start_m),
            float(f.ch_end_m),
            bool(attrs.get("warrants_curve_sign", False)),
        )
    return out


def _overlapping(
    features: dict[str, tuple[str, float, float, bool]], chainage: float, buffer_m: float = 25.0
) -> list[tuple[str, bool]]:
    return [
        (k, sharp)
        for k, s0, s1, sharp in features.values()
        if s0 - buffer_m <= chainage <= s1 + buffer_m
    ]


def build_interventions(
    distress: pd.DataFrame,
    drainage: pd.DataFrame,
    segments: pd.DataFrame,
    observations: pd.DataFrame,
    findings: pd.DataFrame,
    requirements: pd.DataFrame,
    features: pd.DataFrame,
    centreline: pd.DataFrame,
    cfg: Config,
    as_of: date,
    seed: int,
    horizon_months: int | None = None,
    scenario: str = "standard",
    mmp: float | None = None,
) -> pd.DataFrame:
    segs = _segment_table(distress, segments)
    items: list[Item] = []
    policy = cfg.treatments.policy
    quant = cfg.treatments.quantities
    hm = horizon_months if horizon_months is not None else cfg.safety.horizon_months
    horizon = str(hm)
    at_risk_p = cfg.forecast.at_risk_p

    # ---- pavement and drainage candidates -------------------------------------------------
    if len(segs):
        inp, _ = build_inputs(distress, drainage, centreline, as_of, cfg, mmp=mmp)
        assert inp.segment_ids == segs[SEG_ID].tolist()
        n = len(segs)
        dr = drainage.set_index([SEG_ID, "side"])
        df_after = inp.drainage_df.copy()
        masks: dict[str, np.ndarray] = {}
        pending: list[Item] = []
        clear_df = (
            next(t for t in cfg.treatments.treatments if t.code == "DRAIN_CLEAR")
            .effects["drainage_df_after"]
            .value
        )
        for i, s in enumerate(segs.itertuples(index=False)):
            sid, rating = s.segment_id, float(s.rating_now)
            grp = f"pav_{sid}"
            area = float(s.area_m2)

            def add(
                code: str,
                qty: float,
                must: bool = False,
                _i: int = i,
                _sid: str = sid,
                _rating: float = rating,
                _grp: str = grp,
            ) -> None:
                pending.append(Item(code, "segment", _sid, qty, _grp, must, _rating, seg_index=_i))
                masks.setdefault(code, np.zeros(n, dtype=bool))[_i] = True

            if s.cracking_pct > 0 and rating > 2.0:
                add("CRACK_SEAL", float(s.cracking_pct) / 100.0 * area)
            if rating > 2.0 and (s.cracking_pct > 0 or s.ravelling_pct > 0):
                add("MICRO_SURF", area)
            box, n_pot = _pothole_box_area(
                observations, float(s.ch_start_m), float(s.ch_end_m), cfg
            )
            if s.potholes_pct > 0 or n_pot > 0:
                add(
                    "POTHOLE_PATCH",
                    box,
                    must=bool(s.potholes_pct >= policy.must_do_potholes_pct.value),
                )
            if rating <= 2.0:
                add("RENEWAL_BC_30_40", area)
            if rating <= cfg.irc82.bands.poor_max.value:
                add("INVESTIGATE_STRENGTHEN", area)
            # blocked drains on either side
            states = {
                side: (dr.loc[(sid, side)] if (sid, side) in dr.index else None)
                for side in ("L", "R")
            }
            blocked = [
                side
                for side, r in states.items()
                if r is not None and r["state"] == "drain_blocked"
            ]
            if blocked:
                others = [
                    float(r["df_hdm4"])
                    for side, r in states.items()
                    if r is not None and side not in blocked and r["state"] != "not_visible"
                ]
                df_after[i] = max([clear_df, *others])
                pending.append(
                    Item(
                        "DRAIN_CLEAR",
                        "segment",
                        sid,
                        float(s.length_m) * len(blocked),
                        None,
                        scenario == "pre_monsoon" and cfg.forecast.monsoon.blocked_drain_must_do,
                        rating,
                        seg_index=i,
                    )
                )
                masks.setdefault("DRAIN_CLEAR", np.zeros(n, dtype=bool))[i] = True

        scenarios = {
            code: pav.apply_treatment(
                inp, code, m, cfg, df_after if code == "DRAIN_CLEAR" else None
            )
            for code, m in masks.items()
        }
        base, treated = pav.run_scenarios(inp, scenarios, cfg, seed)
        for it in pending:
            i = it.seg_index
            assert i is not None
            row = segs.iloc[i]
            area = float(row["area_m2"])
            costs = pav.segment_costs(area, cfg)
            cost_now = it.qty * _rate(cfg, it.code)
            fut_u = pav.future_cost(base, i, horizon, area, costs, cfg)
            fut_t = pav.future_cost(treated[it.code], i, horizon, area, costs, cfg)
            b_draws = fut_u - fut_t
            it.benefit_pav = pav._bounds(b_draws)
            for m in pav.DELAY_MONTHS:
                if it.code == "DRAIN_CLEAR":
                    delay = b_draws * (m / hm)
                else:
                    delay = pav.needed_cost(it.code, base, i, str(m), cost_now, costs) - cost_now
                it.delay[m] = pav._bounds(np.asarray(delay, dtype=float))
            it.trigger = None if it.code == "DRAIN_CLEAR" else pav.trigger_month(base, i, at_risk_p)
            p12 = float(np.mean(base.rating[horizon][:, i] <= 2.0 + 1e-9))
            seen = [
                f"{name} {row[f'{name}_pct']:.{d}f} %"
                for name, d in (("cracking", 1), ("ravelling", 1), ("potholes", 2))
                if pd.notna(
                    row[f"{name}_pct"]
                )  # a parameter the detectors cannot see is not quoted
            ]
            it.rationale = (
                f"Rating {it.rating_now:.1f}; {', '.join(seen)}; "
                f"chance of reaching 2.0 within {horizon} months {p12:.0%}"
            )
            tcit = next(t.citation for t in cfg.treatments.treatments if t.code == it.code)
            it.citations = [tcit, "IRC:82-2015 §5.3, Table 9.1"]
            it.chainage = float(row["ch_start_m"])
            if it.benefit_pav[0] <= 0.0 and not it.must_do:
                continue  # a treatment with no expected benefit can never be selected
            items.append(it)

    # ---- asset candidates from findings ---------------------------------------------------
    finfo = _feature_info(features)
    reqs = requirements.set_index("req_id") if len(requirements) else requirements
    for f in findings.itertuples(index=False):
        ftype = str(f.finding_type)
        if ftype not in ("missing", *BAD_ASSET_STATES):
            continue
        req = reqs.loc[f.req_id] if (pd.notna(f.req_id) and f.req_id in reqs.index) else None
        win = (
            (
                float(req["window_end_m"] - req["window_start_m"]),
                float(req["window_start_m"]),
                float(req["window_end_m"]),
            )
            if req is not None
            else None
        )
        expected = (
            int(req["expected_count"])
            if (req is not None and pd.notna(req["expected_count"]))
            else None
        )
        asset = str(f.asset_type)
        code: str | None = None
        qty = 1.0
        if asset == "traffic_sign":
            if ftype == "missing":
                code, qty = (
                    ("CHEVRON_SET", float(expected or 1))
                    if f.rule_id == "CHEVRONS"
                    else ("SIGN_INSTALL", 1.0)
                )
            else:
                code = "SIGN_REPLACE"
        elif asset == "delineator" and ftype == "missing":
            code, qty = "DELINEATOR_SET", float(expected or 1)
        elif asset == "crash_barrier":
            code = "BARRIER_INSTALL" if ftype == "missing" else "BARRIER_REPAIR"
            qty = win[0] if win else quant.barrier_unit_length_m.value
        elif asset == "marking" and ftype == "faded":
            code = "MARKING_REPAINT"
            lo, hi = (
                (win[1], win[2]) if win else (float(f.chainage_m) - 1.0, float(f.chainage_m) + 1.0)
            )
            m = observations[
                (observations["class_name"] == "marking_faded")
                & observations["chainage_m"].between(lo, hi)
            ]
            qty = max(float(m["along_m"].fillna(2.0).sum()), 1.0)
        if code is None:
            continue
        # safety effect
        key = (
            cfg.safety.cmf_key[str(f.rule_id)]
            if pd.notna(f.rule_id) and str(f.rule_id) in cfg.safety.cmf_key
            else cfg.safety.cmf_key[f"asset:{asset}"]
        )
        feat = finfo.get(str(req["feature_id"])) if req is not None else None
        near = [(feat[0], feat[3])] if feat else _overlapping(finfo, float(f.chainage_m))
        mult = safety.geometry_multiplier(near, cfg)
        length = max(
            (feat[2] - feat[1]) if feat else (win[0] if win else 0.0),
            quant.min_exposure_length_m.value,
        )
        degraded = ftype in BAD_ASSET_STATES
        ben = safety.asset_benefit(key, length, mult, degraded, cfg, hm)
        rating_seg = None
        item = Item(
            code,
            "finding",
            str(f.finding_id),
            qty,
            None,
            False,
            rating_seg,
            benefit_saf=ben,
            chainage=float(f.chainage_m),
        )
        item.must_do = bool(f.criticality == "critical" and policy.must_do_critical_findings.value)
        for m in pav.DELAY_MONTHS:
            k = m / hm
            item.delay[m] = (ben[0] * k, ben[1] * k, ben[2] * k)
        item.rationale = (
            f"{ftype} {asset.replace('_', ' ')} at chainage {float(f.chainage_m):.0f} m"
            f"{' (' + str(f.rule_id) + ')' if pd.notna(f.rule_id) else ''}; exposure {length:.0f} m, risk multiplier {mult:.1f}"
        )
        item.citations = [
            c
            for c in (
                next(t.citation for t in cfg.treatments.treatments if t.code == code),
                f.citation,
            )
            if isinstance(c, str)
        ]
        items.append(item)

    return _assemble(items, segs, cfg)


def _assemble(items: list[Item], segs: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    cols = [c.name for c in columns("interventions")]
    if not items:
        return pd.DataFrame(columns=cols)
    order = sorted(
        range(len(items)), key=lambda k: (items[k].target_type, items[k].target_id, items[k].code)
    )
    items = [items[k] for k in order]
    ids = [f"iv_{k:05d}" for k in range(len(items))]

    # renewal/strengthening supersede marking repaints inside their segment
    if len(segs):
        for a, it in enumerate(items):
            if it.code not in ("RENEWAL_BC_30_40", "INVESTIGATE_STRENGTHEN"):
                continue
            row = segs[segs[SEG_ID] == it.target_id].iloc[0]
            for b, other in enumerate(items):
                if (
                    other.code == "MARKING_REPAINT"
                    and other.chainage is not None
                    and row["ch_start_m"] <= other.chainage < row["ch_end_m"]
                ):
                    it.conflicts.append(b)
                    other.conflicts.append(a)
                    it.benefit_saf = tuple(
                        x + y for x, y in zip(it.benefit_saf, other.benefit_saf, strict=True)
                    )  # type: ignore[assignment]

    rows = []
    for k, it in enumerate(items):
        t = next(x for x in cfg.treatments.treatments if x.code == it.code)
        rate = float(cfg.costs.items[t.cost_item].rate_inr.value)
        row: dict[str, Any] = {
            "iv_id": ids[k],
            "group_id": it.group_id,
            "target_type": it.target_type,
            "target_id": it.target_id,
            "treatment_code": it.code,
            "qty": it.qty,
            "unit": t.unit,
            "cost_inr": it.qty * rate,
            "benefit_pav_inr": it.benefit_pav[0],
            "benefit_pav_lo": it.benefit_pav[1],
            "benefit_pav_hi": it.benefit_pav[2],
            "benefit_safety_inr": it.benefit_saf[0],
            "benefit_safety_lo": it.benefit_saf[1],
            "benefit_safety_hi": it.benefit_saf[2],
        }
        for m in pav.DELAY_MONTHS:
            d = it.delay.get(m, (0.0, 0.0, 0.0))
            row[f"delay_cost_{m}m"], row[f"delay_cost_{m}m_lo"], row[f"delay_cost_{m}m_hi"] = d
        row.update(
            trigger_month=it.trigger,
            must_do=it.must_do,
            rating_now=it.rating_now,
            conflicts_with=sorted({ids[b] for b in it.conflicts}),
            rationale=it.rationale,
            citations=it.citations,
        )
        rows.append(row)
    return pd.DataFrame(rows)[cols]
