"""Re-survey list: where the system is blind and what to survey next (PLAN §8.14 F16; task D13).

Blind spots come from three places: segments that are not assessable (coverage below the gate),
requirements whose window could not be assessed (no coverage, thin coverage, or only the opposite
direction imaged) and segments whose newest image is older than ``max_image_age_years``. Spots less
than ``resurvey.merge_gap_m`` apart are merged into stretches, ranked by the number of critical
requirements they block and then by length. Reasons: ``no_images``, ``low_coverage``,
``single_direction``, ``poor_quality`` and ``outdated`` (the last is flagged but the images are still used).
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from raasta.core.config import Config
from raasta.core.contracts import columns
from raasta.rules.engine import imaged_intervals, window_coverage

EPS = 1e-9
ORDER = ("no_images", "single_direction", "poor_quality", "low_coverage", "outdated")
ACTIONS = {
    "no_images": "Survey this stretch: there is no usable imagery",
    "single_direction": "Survey in the opposite direction",
    "poor_quality": "Re-survey in daylight with a steady, in-focus camera",
    "low_coverage": "Re-survey: part of the stretch was not imaged",
    "outdated": "Refresh the imagery: the newest image is older than {years:g} years",
}


def _viewed(qc: pd.DataFrame, cfg: Config, keep: bool) -> list[tuple[float, float, int]]:
    """Chainage range seen by each image (kept or dropped) with its row index."""
    z0, z1 = cfg.pipeline.projection.z_min_m, cfg.pipeline.projection.z_max_m
    k = qc[(qc["keep"] == keep) & qc["chainage_m"].notna()]
    if not keep:
        k = k[k["reason"].notna()]
    return [
        (float(c) + z0, float(c) + z1, i) for i, c in zip(k.index, k["chainage_m"], strict=True)
    ]


def _overlaps(lo: float, hi: float, spans: list[tuple[float, float, int]]) -> list[int]:
    return [i for a, b, i in spans if a < hi and b > lo]


def build_resurvey(
    segments: pd.DataFrame,
    requirements: pd.DataFrame,
    findings: pd.DataFrame,
    images: pd.DataFrame,
    qc: pd.DataFrame,
    as_of: date,
    cfg: Config,
) -> pd.DataFrame:
    min_cov = cfg.pipeline.matching.min_window_coverage
    max_age = cfg.pipeline.max_image_age_years
    gap = cfg.pipeline.resurvey.merge_gap_m
    qc = qc.reset_index(drop=True)
    captured = pd.to_datetime(images.set_index("image_id")["captured_at"], utc=True)
    kept_spans = _viewed(qc, cfg, True)
    dropped_spans = _viewed(qc, cfg, False)
    seen = imaged_intervals(qc, cfg)
    opposite = {"forward": "backward", "backward": "forward"}

    spots: list[tuple[float, float, str]] = []  # (start, end, reason)
    for s in segments.itertuples(index=False):
        lo, hi = float(s.ch_start_m), float(s.ch_end_m)
        near = _overlaps(lo, hi, kept_spans)
        if not s.assessable:
            spots.append((lo, hi, "no_images" if s.coverage_frac <= EPS else "low_coverage"))
            if _overlaps(lo, hi, dropped_spans):
                spots.append((lo, hi, "poor_quality"))
        elif near:
            newest = max(captured[qc["image_id"].iloc[i]] for i in near)
            if (pd.Timestamp(as_of, tz="UTC") - newest).days / 365.25 > max_age:
                spots.append((lo, hi, "outdated"))

    blocked: list[tuple[float, float, str]] = []  # not_assessable requirement windows
    na = findings[findings["finding_type"] == "not_assessable"]
    req = requirements.set_index("req_id")
    for f in na.itertuples(index=False):
        r = req.loc[f.req_id]
        lo, hi, d = float(r["window_start_m"]), float(r["window_end_m"]), str(r["direction"])
        if window_coverage(lo, hi, seen[d]) >= min_cov:
            continue
        if window_coverage(lo, hi, seen[opposite[d]]) >= min_cov:
            reason = "single_direction"
        elif window_coverage(lo, hi, seen["forward"] + seen["backward"]) <= EPS:
            reason = "no_images"
        else:
            reason = "low_coverage"
        spots.append((lo, hi, reason))
        if _overlaps(lo, hi, dropped_spans):
            spots.append((lo, hi, "poor_quality"))
        if f.criticality == "critical":
            blocked.append((lo, hi, str(f.req_id)))

    stretches: list[list[float | set[str]]] = []
    for lo, hi, reason in sorted(spots):
        if stretches and lo <= float(stretches[-1][1]) + gap:
            stretches[-1][1] = max(float(stretches[-1][1]), hi)
            assert isinstance(stretches[-1][2], set)
            stretches[-1][2].add(reason)
        else:
            stretches.append([lo, hi, {reason}])

    rows = []
    for lo_, hi_, reasons in stretches:
        lo, hi = float(lo_), float(hi_)
        assert isinstance(reasons, set)
        ordered = [r for r in ORDER if r in reasons]
        over = segments.assign(
            o=lambda d, lo=lo, hi=hi: (
                d["ch_end_m"].clip(upper=hi) - d["ch_start_m"].clip(lower=lo)
            ).clip(lower=0)
        ).query("o > 0")
        cov = (
            float((over["o"] * over["coverage_frac"]).sum() / over["o"].sum()) if len(over) else 0.0
        )
        near = _overlaps(lo, hi, kept_spans)
        last = max((captured[qc["image_id"].iloc[i]] for i in near), default=None)
        rows.append(
            {
                "stretch_id": f"rs_{round(lo):06d}",
                "ch_start_m": lo,
                "ch_end_m": hi,
                "length_m": hi - lo,
                "reasons": ordered,
                "coverage_frac": cov,
                "n_critical_requirements_blocked": sum(
                    1 for a, b, _ in blocked if a < hi and b > lo
                ),
                "last_capture_date": None if last is None else last.to_pydatetime(),
                "recommended_action": "; ".join(ACTIONS[r].format(years=max_age) for r in ordered),
            }
        )
    out = pd.DataFrame(rows, columns=[c.name for c in columns("resurvey")])
    return out.sort_values(
        ["n_critical_requirements_blocked", "length_m", "ch_start_m"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
