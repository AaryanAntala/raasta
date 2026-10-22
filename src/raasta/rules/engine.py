"""Requirement generation and matching for the compliance rules (PLAN §8.8; task D8).

``generate_requirements`` turns rules plus geometry features into *requirements*: what should exist,
where (a chainage window), on which side and how critical it is. ``match_requirements`` compares
them with what was observed and returns typed findings.

Key behaviours
--------------
* ``both_approaches`` rules also generate a ``backward`` requirement (for traffic coming the other
  way). The survey is single-direction, so those are reported ``not_assessable`` unless images from
  the opposite direction cover the window.
* A window is assessable only if at least ``matching.min_window_coverage`` of it was imaged (by images
  of the right direction, each covering ``z_min``..``z_max`` metres ahead of the camera).
* ``missing`` is reported only for assessable windows. Sign requirements need the right sign type
  (a curve-right sign does not satisfy a reverse-bend requirement).
* Rules with ``spacing`` need at least half of the expected units (``expected_count``) in the window.
* Markings: only *faded* markings are detected, so the marking rule reports ``faded`` findings and
  never ``missing`` / ``present_ok`` (absence of markings cannot be observed).
* Observed assets with a bad condition that no requirement matched become condition-only findings.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import pandas as pd

from raasta.core.config import Config, Rule, RuleRequirement
from raasta.core.contracts import columns
from raasta.rules.expr import RuleError, safe_eval

ASSET_CLASS = {
    "traffic_sign": "traffic_sign",
    "crash_barrier": "crash_barrier",
    "delineator": "delineator",
    "marking": "marking_faded",
}
BAD_CONDITIONS = ("damaged", "obscured", "faded")  # worst first
MIN_SHARE_OF_EXPECTED = 0.5
EVIDENCE_IMAGES = 3


# --------------------------------------------------------------------------------------------
# lookup tables
# --------------------------------------------------------------------------------------------
def siting_distance(v_kmh: float, cfg: Config) -> SimpleNamespace:
    """IRC:67-2012 Table 15.1: size and siting distance by design speed."""
    rows = cfg.rules.tables.siting_distance
    row = next(
        (r for r in rows if r.speed_max_kmh is not None and v_kmh <= r.speed_max_kmh), rows[-1]
    )
    return SimpleNamespace(
        min=row.distance_min_m.value, max=row.distance_max_m.value, size_mm=row.sign_size_mm
    )


def chevron_spacing(radius_m: float, cfg: Config) -> SimpleNamespace:
    """IRC:67-2012 Table 15.3, linearly interpolated between tabulated radii."""
    rows = cfg.rules.tables.chevron_spacing
    if radius_m <= rows[0].radius_m:
        r = rows[0]
        return SimpleNamespace(on_curve=r.on_curve_m.value, before_curve=r.before_curve_m.value)
    if radius_m >= rows[-1].radius_m:
        r = rows[-1]
        return SimpleNamespace(on_curve=r.on_curve_m.value, before_curve=r.before_curve_m.value)
    for a, b in pairwise(rows):
        if a.radius_m <= radius_m <= b.radius_m:
            t = (radius_m - a.radius_m) / (b.radius_m - a.radius_m)
            return SimpleNamespace(
                on_curve=a.on_curve_m.value + t * (b.on_curve_m.value - a.on_curve_m.value),
                before_curve=a.before_curve_m.value
                + t * (b.before_curve_m.value - a.before_curve_m.value),
            )
    raise RuleError(f"no chevron row for radius {radius_m}")  # pragma: no cover


def delineator_spacing(radius_m: float, cfg: Config) -> float:
    d = cfg.rules.tables.delineator_spacing
    return float(min(d.max_m.value, max(d.min_m.value, d.ratio.value * radius_m)))


# --------------------------------------------------------------------------------------------
# requirement generation (S12)
# --------------------------------------------------------------------------------------------
def _namespace(d: Any) -> SimpleNamespace:
    return SimpleNamespace(**{k: (v.value if hasattr(v, "value") else v) for k, v in d})


def _context(
    cfg: Config, v_design: float, attrs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Callable[..., Any]]]:
    w = cfg.rules.tables.warrants
    warrants = SimpleNamespace(
        curve_speed_diff_kmh=w.curve_speed_diff_kmh.value,
        reverse_bend_max_tangent_m_plain=w.reverse_bend_max_tangent_m_plain.value,
        reverse_bend_max_tangent_m_hills=w.reverse_bend_max_tangent_m_hills.value,
    )
    radius = attrs.get("radius_m")
    v_app = float(attrs.get("v_app_kmh", v_design))
    names: dict[str, Any] = {
        "V_app": v_app,
        "V_safe": float(attrs.get("v_safe_kmh", v_app)),
        "R": float(radius) if radius is not None else math.inf,
        "direction": attrs.get("direction"),
        "junction_type": attrs.get("junction_type"),
        "curve_radius_max_m": cfg.pipeline.geometry.curve_radius_max_m.value,
        "warrants": warrants,
        "siting_distance": siting_distance(v_app, cfg),
    }
    if radius is not None:
        names["chevron_spacing"] = chevron_spacing(float(radius), cfg)
    funcs: dict[str, Callable[..., Any]] = {
        "irc79_curve_spacing": lambda r: delineator_spacing(float(r), cfg)
    }
    return names, funcs


def _sides(spec: str, attrs: dict[str, Any]) -> list[str]:
    if spec == "left":
        return ["L"]
    if spec == "right":
        return ["R"]
    if spec == "both":
        return ["L", "R"]
    if spec == "any":
        return ["any"]
    if spec == "outside_of_curve":
        # vehicles drive on the left: the outside of a right-hand curve is the left side
        return ["L"] if attrs.get("direction") == "right" else ["R"]
    raise RuleError(f"unknown side {spec!r}")


def _window(
    req: RuleRequirement,
    s0: float,
    s1: float,
    names: dict[str, Any],
    funcs: dict[str, Callable[..., Any]],
    backward: bool,
) -> tuple[float, float]:
    a = float(safe_eval(req.window.from_m, names, funcs))
    b = float(safe_eval(req.window.to_m, names, funcs))
    ref = req.window.reference
    if not backward:
        base0, base1 = {
            "feature_start": (s0, s0),
            "feature_end": (s1, s1),
            "feature_centre": ((s0 + s1) / 2, (s0 + s1) / 2),
            "feature_extent": (s0, s1),
        }[ref]
        lo, hi = base0 + a, base1 + b
    else:  # mirror for traffic approaching from the far end
        base0, base1 = {
            "feature_start": (s1, s1),
            "feature_end": (s0, s0),
            "feature_centre": ((s0 + s1) / 2, (s0 + s1) / 2),
            "feature_extent": (s0, s1),
        }[ref]
        lo, hi = base0 - b, base1 - a
    return (min(lo, hi), max(lo, hi))


def generate_requirements(
    features: pd.DataFrame, segments: pd.DataFrame, cfg: Config, v_design: float
) -> pd.DataFrame:
    """Requirements implied by the enabled rules for every matching feature."""
    out: list[dict[str, Any]] = []
    by_type = {t: g for t, g in features.groupby("type")}
    seg_features = pd.DataFrame(
        {
            "feature_id": segments["segment_id"],
            "type": "segment",
            "ch_start_m": segments["ch_start_m"],
            "ch_end_m": segments["ch_end_m"],
            "side": None,
            "attrs": "{}",
        }
    )
    by_type["segment"] = seg_features

    for rule in cfg.rules.rules:
        if not rule.enabled:
            continue
        for feat in by_type.get(rule.trigger.feature, pd.DataFrame()).itertuples(index=False):
            attrs = json.loads(feat.attrs)
            names, funcs = _context(cfg, v_design, attrs)
            if rule.trigger.where and not safe_eval(rule.trigger.where, names, funcs):
                continue
            fmt = dict(attrs)
            for req in rule.require:
                sides = _sides(req.side, attrs)
                spacing = float(safe_eval(req.spacing, names, funcs)) if req.spacing else None
                for backward in [False, True] if req.both_approaches else [False]:
                    lo, hi = _window(
                        req, float(feat.ch_start_m), float(feat.ch_end_m), names, funcs, backward
                    )
                    expected = max(1, math.floor((hi - lo) / spacing)) if spacing else None
                    for side in sides:
                        out.append(
                            {
                                "rule_id": rule.id,
                                "feature_id": feat.feature_id,
                                "asset_type": req.asset,
                                "sign_type": req.sign_type.format_map(fmt)
                                if req.sign_type
                                else None,
                                "side": (
                                    {"L": "R", "R": "L"}.get(side, side) if backward else side
                                ),
                                "window_start_m": lo,
                                "window_end_m": hi,
                                "direction": "backward" if backward else "forward",
                                "spacing_m": spacing,
                                "expected_count": expected,
                                "criticality": rule.criticality,
                                "citation": rule.citation,
                                "rule_status": rule.status,
                            }
                        )
    cols = [c.name for c in columns("requirements")]
    if not out:
        return pd.DataFrame(columns=cols)
    df = (
        pd.DataFrame(out)
        .sort_values(["window_start_m", "rule_id", "direction", "side"])
        .reset_index(drop=True)
    )
    df.insert(0, "req_id", [f"req_{i:05d}" for i in range(len(df))])
    return df[cols]


# --------------------------------------------------------------------------------------------
# matching (S13)
# --------------------------------------------------------------------------------------------
Interval = tuple[float, float]


def _merge(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def imaged_intervals(qc: pd.DataFrame, cfg: Config) -> dict[str, list[Interval]]:
    """Chainage ranges seen by kept images, per travel direction relative to the corridor."""
    z0, z1 = cfg.pipeline.projection.z_min_m, cfg.pipeline.projection.z_max_m
    k = qc[qc["keep"] & qc["chainage_m"].notna()]
    fwd = k[k["heading_delta_deg"].fillna(0.0) < 90.0]["chainage_m"].tolist()
    bwd = k[k["heading_delta_deg"].fillna(0.0) >= 90.0]["chainage_m"].tolist()
    return {
        "forward": _merge([(c + z0, c + z1) for c in fwd]),
        "backward": _merge([(c - z1, c - z0) for c in bwd]),
    }


def window_coverage(lo: float, hi: float, intervals: list[Interval]) -> float:
    if hi - lo <= 1e-9:
        return 1.0 if any(a <= lo <= b for a, b in intervals) else 0.0
    covered = sum(max(0.0, min(hi, b) - max(lo, a)) for a, b in intervals)
    return min(1.0, covered / (hi - lo))


def _worst_condition(conditions: list[str | None]) -> str | None:
    for bad in BAD_CONDITIONS:
        if bad in conditions:
            return bad
    return None


def _evidence_for_window(qc: pd.DataFrame, lo: float, hi: float, cfg: Config) -> list[str]:
    """Up to three images that look at the middle of a window (for 'missing' findings)."""
    z0, z1 = cfg.pipeline.projection.z_min_m, cfg.pipeline.projection.z_max_m
    mid = (lo + hi) / 2
    near = qc[
        qc["keep"]
        & qc["chainage_m"].notna()
        & (qc["chainage_m"] + z0 <= mid)
        & (qc["chainage_m"] + z1 >= mid)
    ]
    if near.empty:
        return []
    near = near.sort_values("chainage_m")
    idx = sorted({0, len(near) // 2, len(near) - 1})[:EVIDENCE_IMAGES]
    return [str(near["image_id"].iloc[i]) for i in idx]


def match_requirements(
    requirements: pd.DataFrame,
    obs: pd.DataFrame,
    qc: pd.DataFrame,
    cfg: Config,
    *,
    blind: frozenset[str] = frozenset(),
    sign_types_known: bool = True,
) -> pd.DataFrame:
    """Compare each requirement with the observations near it.

    A requirement is ``not_assessable`` (never ``missing``) when its window was not imaged, when the detectors
    cannot see its asset class yet (``blind``), or when it asks for a sign type while detected signs carry no type
    and some sign stands in the window. With no sign of any kind in the window it is ``missing``. A one-sided barrier
    requirement is ``not_assessable`` when a barrier was seen only on the opposite side of the window.
    """
    tol = cfg.pipeline.matching.tolerance_m
    min_cov = cfg.pipeline.matching.min_window_coverage
    intervals = imaged_intervals(qc, cfg)
    assets = obs[obs["kind"] == "asset"]
    rows: list[dict[str, Any]] = []
    matched_ids: set[str] = set()

    for r in requirements.itertuples(index=False):
        lo, hi = float(r.window_start_m), float(r.window_end_m)
        cov = window_coverage(lo, hi, intervals[str(r.direction)])
        base = {
            "req_id": r.req_id,
            "obs_id": None,
            "rule_id": r.rule_id,
            "asset_type": r.asset_type,
            "criticality": r.criticality,
            "citation": r.citation,
            "rule_status": r.rule_status,
        }
        is_marking = r.asset_type == "marking"
        if cov < min_cov:
            rows.append(
                {
                    **base,
                    "finding_type": "not_assessable",
                    "chainage_m": (lo + hi) / 2,
                    "evidence_image_ids": [],
                    "matched_obs_id": None,
                    "confidence": cov,
                }
            )
            continue
        cls = ASSET_CLASS[str(r.asset_type)]
        cand = assets[assets["class_name"] == cls]
        cand = cand[(cand["chainage_m"] >= lo - tol) & (cand["chainage_m"] <= hi + tol)]
        other_side_seen = False
        if r.side in ("L", "R"):
            other_side_seen = bool((cand["side"] != r.side).any())
            cand = cand[cand["side"] == r.side]
        untyped_sign_here = pd.notna(r.sign_type) and not sign_types_known and not cand.empty
        # barrier boxes are loose and one forward camera sees the far side badly (field audit: 4 of 7 NH-352 and 4 of 6
        # NH-48 bridge-approach "missing" findings had a barrier in the photos): a barrier seen only on the other side
        # is not evidence that this side has none
        far_side_barrier = cls == "crash_barrier" and cand.empty and other_side_seen
        if cls in blind or untyped_sign_here or far_side_barrier:
            rows.append(
                {
                    **base,
                    "finding_type": "not_assessable",
                    "chainage_m": (lo + hi) / 2,
                    "evidence_image_ids": _evidence_for_window(qc, lo, hi, cfg),
                    "matched_obs_id": None,
                    "confidence": None,
                }
            )
            continue
        if pd.notna(r.sign_type):
            cand = cand[cand["sign_type"] == r.sign_type]
        needed = (
            1
            if pd.isna(r.expected_count)
            else math.ceil(MIN_SHARE_OF_EXPECTED * int(r.expected_count))
        )
        if len(cand) < needed or cand.empty:
            if is_marking:
                continue  # absence of markings cannot be observed
            rows.append(
                {
                    **base,
                    "finding_type": "missing",
                    "chainage_m": (lo + hi) / 2,
                    "evidence_image_ids": _evidence_for_window(qc, lo, hi, cfg),
                    "matched_obs_id": None,
                    "confidence": cov,
                }
            )
            continue
        best = cand.sort_values(["mean_score", "obs_id"], ascending=[False, True]).iloc[0]
        matched_ids.update(cand["obs_id"])
        worst = "faded" if is_marking else _worst_condition(cand["condition"].tolist())
        rows.append(
            {
                **base,
                "finding_type": worst or "present_ok",
                "chainage_m": float(best["chainage_m"]),
                "evidence_image_ids": list(dict.fromkeys(cand["best_image_id"]))[:EVIDENCE_IMAGES],
                "matched_obs_id": str(best["obs_id"]),
                "confidence": float(cand["mean_score"].mean()),
            }
        )

    # condition-only findings for bad assets that no requirement accounted for
    bad = assets[
        assets["condition"].isin(BAD_CONDITIONS) | (assets["class_name"] == "marking_faded")
    ]
    for o in bad.itertuples(index=False):
        if o.obs_id in matched_ids:
            continue
        cond = "faded" if o.class_name == "marking_faded" else str(o.condition)
        asset = {v: k for k, v in ASSET_CLASS.items()}[o.class_name]
        rows.append(
            {
                "req_id": None,
                "obs_id": o.obs_id,
                "rule_id": None,
                "asset_type": asset,
                "criticality": None,
                "citation": None,
                "rule_status": None,
                "finding_type": cond,
                "chainage_m": float(o.chainage_m),
                "evidence_image_ids": [str(o.best_image_id)],
                "matched_obs_id": None,
                "confidence": float(o.mean_score),
            }
        )

    cols = [c.name for c in columns("findings")]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = (
        pd.DataFrame(rows)
        .sort_values(["chainage_m", "rule_id", "req_id"], na_position="last")
        .reset_index(drop=True)
    )
    df.insert(0, "finding_id", [f"fnd_{i:05d}" for i in range(len(df))])
    df["detail"] = None
    return df[cols]


def rule_ids(rules: list[Rule]) -> list[str]:
    return [r.id for r in rules]
