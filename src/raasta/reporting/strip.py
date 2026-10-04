"""Chainage strip chart (PLAN §8.14 F14; task E4).

``render_strip(repo, from_m, to_m, plan=None)`` returns one SVG document with one sheet per kilometre. Tracks, top to
bottom: chainage ruler, road schematic (curves, junctions, schools, bridges, level crossings, water), IRC:82 band per
100 m (number inside; hatched grey = not assessable), cracking and pothole bars, assets left and right of the road
(shape by type, colour and a cross for a bad condition), findings (cross = missing, ! = damaged or faded, ? = not
assessable), drainage left and right, 12-month risk of reaching rating 2.0, imaging coverage, and the plan's works
(solid = selected, hatched = deferred, with cost). Elements carry ``data-*`` attributes (segment, finding, work ids)
for hover and click-through. The output depends only on the run and the arguments, so it is reproducible.
"""

from __future__ import annotations

import math
from typing import Any
from xml.sax.saxutils import escape, quoteattr

import pandas as pd

from raasta.db.repo import FileRepo

SHEET_M = 1000.0
PX_PER_M = 1.2
LEFT = 130  # label column
WIDTH = LEFT + int(SHEET_M * PX_PER_M) + 20
TRACKS: tuple[tuple[str, str, int], ...] = (
    ("ruler", "Chainage (m)", 26),
    ("road", "Road", 44),
    ("rating", "IRC:82 rating", 30),
    ("distress", "Cracking / potholes %", 40),
    ("assets_L", "Assets, left", 22),
    ("assets_R", "Assets, right", 22),
    ("findings", "Findings", 26),
    ("drain_L", "Drainage, left", 14),
    ("drain_R", "Drainage, right", 14),
    ("risk", "Risk by 12 months", 16),
    ("coverage", "Imaged", 12),
    ("plan", "Plan", 30),
)
GAP = 4
ASSET_SHAPES = {
    "traffic_sign": "triangle",
    "crash_barrier": "square",
    "delineator": "circle",
    "marking_faded": "bar",
}
DISTRESS_FULL_PCT = 10.0  # a bar is full height at 10 % of the imaged area
CROSS = "\u00d7"  # multiplication sign, drawn as a cross
FEATURE_GLYPHS = {
    "junction": "J",
    "school": "S",
    "bridge": "B",
    "level_crossing": "X",
    "water": "W",
}


def _fmt(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _inr(v: float) -> str:
    """Indian-style short rupee label (lakh and crore)."""
    if v >= 1e7:
        return f"₹{v / 1e7:.2f} cr"
    if v >= 1e5:
        return f"₹{v / 1e5:.1f} L"
    return f"₹{v:,.0f}"


class _Sheet:
    def __init__(
        self, start_m: float, end_m: float, top: float, colours: dict[str, str], with_plan: bool
    ) -> None:
        self.start, self.end, self.top, self.c = start_m, end_m, top, colours
        self.parts: list[str] = []
        self.rows: dict[str, tuple[float, float]] = {}
        y = top + 24
        for key, label, h in TRACKS:
            if key == "plan" and not with_plan:
                continue
            self.rows[key] = (y, h)
            self.parts.append(
                f'<text x="6" y="{_fmt(y + h / 2 + 4)}" class="lbl">{escape(label)}</text>'
            )
            y += h + GAP
        self.height = y - top + 6

    def x(self, ch: float) -> float:
        return LEFT + (min(max(ch, self.start), self.end) - self.start) * PX_PER_M

    def add(self, s: str) -> None:
        self.parts.append(s)


def _attrs(**kw: Any) -> str:
    return "".join(
        f" data-{k.replace('_', '-')}={quoteattr(str(v))}" for k, v in kw.items() if v is not None
    )


def render_strip(
    repo: FileRepo, from_m: float, to_m: float, plan: dict[str, Any] | None = None
) -> str:
    length = float(repo.corridor()["length_km"]) * 1000.0
    from_m, to_m = max(0.0, from_m), min(length, to_m)
    if to_m <= from_m:
        raise ValueError("the chainage range is empty")
    colours = repo.cfg.pipeline.strip_colours
    seg = repo.segment_table()
    feats = repo.features()
    obs = repo.observations()
    finds = repo.findings_table()
    works = None
    if plan is not None:
        scenario = plan.get("scenario") or plan.get("params", {}).get("scenario") or "standard"
        works = repo.intervention_table(scenario)
        chosen = set(plan.get("selected_iv_ids") or [])
        works = works.assign(selected=works["iv_id"].isin(chosen))
        deferred = {d["iv_id"] for d in plan.get("deferred") or []}
        works = works[works["selected"] | works["iv_id"].isin(deferred)]

    sheets: list[_Sheet] = []
    top = 0.0
    start = math.floor(from_m / SHEET_M) * SHEET_M
    while start < to_m:
        sh = _Sheet(max(start, from_m), min(start + SHEET_M, to_m), top, colours, works is not None)
        _draw(sh, seg, feats, obs, finds, works)
        sheets.append(sh)
        top += sh.height
        start += SHEET_M

    defs = (
        '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="6" height="6" fill="#ffffff"/><line x1="0" y1="0" x2="0" y2="6" stroke="{colours["not_assessable"]}" stroke-width="2"/>'
        "</pattern><style>.lbl{font:11px sans-serif;fill:#212121}.num{font:10px sans-serif;fill:#ffffff;text-anchor:middle}"
        ".tick{font:9px sans-serif;fill:#424242;text-anchor:middle}.glyph{font:bold 10px sans-serif;text-anchor:middle}"
        ".cost{font:9px sans-serif;fill:#212121}</style></defs>"
    )
    body = "".join("".join(sh.parts) for sh in sheets)
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{_fmt(top)}" viewBox="0 0 {WIDTH} {_fmt(top)}"'
        f' data-corridor={quoteattr(repo.corridor_id)} data-from-m="{_fmt(from_m)}" data-to-m="{_fmt(to_m)}">'
    )
    return head + defs + body + "</svg>"


def _draw(
    sh: _Sheet,
    seg: pd.DataFrame,
    feats: Any,
    obs: Any,
    finds: pd.DataFrame,
    works: pd.DataFrame | None,
) -> None:
    c = sh.c
    a, b = sh.start, sh.end
    sh.add(
        f'<text x="{LEFT}" y="{_fmt(sh.top + 14)}" class="lbl">Sheet km {_fmt(a / 1000)} to {_fmt(b / 1000)}</text>'
    )

    # ruler: ticks every 100 m, labels every 500 m
    y, h = sh.rows["ruler"]
    for ch in range(int(math.ceil(a / 100) * 100), int(b) + 1, 100):
        x = sh.x(ch)
        sh.add(
            f'<line x1="{_fmt(x)}" y1="{_fmt(y + h - 8)}" x2="{_fmt(x)}" y2="{_fmt(y + h)}" stroke="#616161"/>'
        )
        if ch % 500 == 0:
            sh.add(f'<text x="{_fmt(x)}" y="{_fmt(y + 10)}" class="tick">{ch}</text>')

    # road schematic with features
    y, h = sh.rows["road"]
    mid = y + h / 2
    sh.add(
        f'<line x1="{_fmt(sh.x(a))}" y1="{_fmt(mid)}" x2="{_fmt(sh.x(b))}" y2="{_fmt(mid)}" stroke="{c["road"]}" stroke-width="4"/>'
    )
    for f in feats.sort_values(["ch_start_m", "feature_id"]).itertuples():
        if f.ch_end_m < a or f.ch_start_m > b:
            continue
        x0, x1 = sh.x(f.ch_start_m), sh.x(f.ch_end_m)
        if f.type == "curve":
            sh.add(
                f'<path d="M{_fmt(x0)},{_fmt(mid)} Q{_fmt((x0 + x1) / 2)},{_fmt(y + 2)} {_fmt(x1)},{_fmt(mid)}" fill="none" stroke="{c["road"]}" stroke-width="2"{_attrs(feature_id=f.feature_id)}/>'
            )
        elif f.type in FEATURE_GLYPHS:
            sh.add(
                f'<text x="{_fmt((x0 + x1) / 2)}" y="{_fmt(y + h - 3)}" class="glyph" fill="{c["road"]}"{_attrs(feature_id=f.feature_id)}>{FEATURE_GLYPHS[f.type]}</text>'
            )

    # rating band per segment, and the per-segment tracks
    for s in seg.itertuples():
        if s.ch_end_m <= a or s.ch_start_m >= b:
            continue
        x0, x1 = sh.x(s.ch_start_m), sh.x(s.ch_end_m)
        w = max(x1 - x0 - 1, 1)
        seg_attr = _attrs(segment_id=s.segment_id)
        y, h = sh.rows["rating"]
        if isinstance(s.band, str):
            sh.add(
                f'<rect x="{_fmt(x0)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{h}" fill="{c[s.band.lower()]}"{seg_attr}/>'
            )
            sh.add(
                f'<text x="{_fmt(x0 + w / 2)}" y="{_fmt(y + h / 2 + 4)}" class="num">{s.rating_irc_norm:.1f}</text>'
            )
        else:
            sh.add(
                f'<rect x="{_fmt(x0)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{h}" fill="url(#hatch)"{seg_attr}/>'
            )
        y, h = sh.rows["distress"]
        for k, (col, key) in enumerate(
            (("cracking_pct", "cracking"), ("potholes_pct", "potholes"))
        ):
            v = getattr(s, col)
            if pd.notna(v) and v > 0:
                bh = max(
                    2.0, h * min(float(v), DISTRESS_FULL_PCT) / DISTRESS_FULL_PCT
                )  # any distress is visible
                sh.add(
                    f'<rect x="{_fmt(x0 + 2 + k * w / 2)}" y="{_fmt(y + h - bh)}" width="{_fmt(max(w / 2 - 3, 1))}" height="{_fmt(bh)}" fill="{c[key]}"{seg_attr}/>'
                )
        for side in ("L", "R"):
            state = s.drain_left if side == "L" else s.drain_right
            y, h = sh.rows[f"drain_{side}"]
            key = {
                "drain_clear": "drain_clear",
                "drain_blocked": "drain_blocked",
                "no_drain_visible": "drain_absent",
            }.get(state or "")
            fill = c[key] if key else "url(#hatch)"
            sh.add(
                f'<rect x="{_fmt(x0)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{h}" fill="{fill}"{seg_attr}/>'
            )
            if state == "drain_blocked":
                sh.add(
                    f'<text x="{_fmt(x0 + w / 2)}" y="{_fmt(y + h - 3)}" class="glyph" fill="#ffffff">{CROSS}</text>'
                )
        y, h = sh.rows["risk"]
        p = s.p_below_2_12m
        if pd.notna(p):
            sh.add(
                f'<rect x="{_fmt(x0)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{h}" fill="{c["risk_high"]}" fill-opacity="{_fmt(0.1 + 0.9 * float(p))}"{seg_attr}/>'
            )
            if p >= 0.5:
                sh.add(
                    f'<text x="{_fmt(x0 + w / 2)}" y="{_fmt(y + h - 3)}" class="glyph" fill="#ffffff">!</text>'
                )
        else:
            sh.add(
                f'<rect x="{_fmt(x0)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{h}" fill="url(#hatch)"{seg_attr}/>'
            )
        y, h = sh.rows["coverage"]
        cover_w = w * min(max(float(s.coverage_frac), 0.0), 1.0)
        sh.add(
            f'<rect x="{_fmt(x0)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{h}" fill="url(#hatch)"{seg_attr}/>'
        )
        sh.add(
            f'<rect x="{_fmt(x0)}" y="{_fmt(y)}" width="{_fmt(cover_w)}" height="{h}" fill="{c["imaged"]}"{seg_attr}/>'
        )

    # assets left and right
    for o in obs[obs["kind"] == "asset"].sort_values(["chainage_m", "obs_id"]).itertuples():
        if not (a <= o.chainage_m <= b) or o.side not in ("L", "R"):
            continue
        y, h = sh.rows[f"assets_{o.side}"]
        x, cy = sh.x(o.chainage_m), y + h / 2
        bad = o.condition in ("damaged", "faded", "obscured") or o.class_name == "marking_faded"
        fill = c["asset_bad"] if bad else c["asset_ok"]
        at = _attrs(
            obs_id=o.obs_id, sign_type=o.sign_type if isinstance(o.sign_type, str) else None
        )
        shape = ASSET_SHAPES.get(o.class_name, "circle")
        if shape == "triangle":
            sh.add(
                f'<path d="M{_fmt(x)},{_fmt(cy - 6)} L{_fmt(x + 6)},{_fmt(cy + 5)} L{_fmt(x - 6)},{_fmt(cy + 5)} Z" fill="{fill}"{at}/>'
            )
        elif shape == "square":
            sh.add(
                f'<rect x="{_fmt(x - 5)}" y="{_fmt(cy - 5)}" width="10" height="10" fill="{fill}"{at}/>'
            )
        elif shape == "bar":
            sh.add(
                f'<rect x="{_fmt(x - 8)}" y="{_fmt(cy - 2)}" width="16" height="4" fill="{fill}"{at}/>'
            )
        else:
            sh.add(f'<circle cx="{_fmt(x)}" cy="{_fmt(cy)}" r="4" fill="{fill}"{at}/>')
        if bad:
            sh.add(
                f'<text x="{_fmt(x)}" y="{_fmt(cy + 4)}" class="glyph" fill="#ffffff">{CROSS}</text>'
            )

    # findings
    y, h = sh.rows["findings"]
    glyphs = {
        "missing": CROSS,
        "damaged": "!",
        "faded": "!",
        "obscured": "!",
        "not_assessable": "?",
    }
    for f in finds.sort_values(["chainage_m", "finding_id"]).itertuples():
        if not (a <= f.chainage_m <= b) or f.finding_type == "present_ok":
            continue
        critical = f.criticality == "critical"
        fill = (
            c["finding_critical"]
            if critical
            else (c["not_assessable"] if f.finding_type == "not_assessable" else c["finding"])
        )
        size = 13 if critical else 10
        sh.add(
            f'<text x="{_fmt(sh.x(f.chainage_m))}" y="{_fmt(y + h / 2 + size / 3)}" class="glyph" font-size="{size}" fill="{fill}"'
            f"{_attrs(finding_id=f.finding_id, rule_id=f.rule_id if isinstance(f.rule_id, str) else None)}>{glyphs.get(f.finding_type, '•')}</text>"
        )

    # plan works: one mark per location (several works can share a segment), ids of all works in data-*
    if works is not None:
        y, h = sh.rows["plan"]
        for (ch0, ch1), g in works.groupby(["ch_from_m", "ch_to_m"], sort=True):
            if ch1 < a or ch0 > b:
                continue
            x0, x1 = sh.x(ch0), sh.x(ch1)
            selected = g[g["selected"]]
            fill = c["plan_selected"] if len(selected) else "url(#hatch)"
            at = _attrs(
                iv_ids=" ".join(sorted(g["iv_id"])),
                selected_iv_ids=" ".join(sorted(selected["iv_id"])) or None,
                treatments=" ".join(sorted(set(g["treatment_code"]))),
            )
            if x1 - x0 < 3:
                sh.add(
                    f'<circle cx="{_fmt(x0)}" cy="{_fmt(y + 8)}" r="4" fill="{fill}" stroke="{c["plan_deferred"]}"{at}/>'
                )
            else:
                sh.add(
                    f'<rect x="{_fmt(x0)}" y="{_fmt(y + 2)}" width="{_fmt(x1 - x0 - 1)}" height="12" fill="{fill}" stroke="{c["plan_deferred"]}"{at}/>'
                )
            label = _inr(float(selected["cost_inr"].sum())) if len(selected) else "deferred"
            if len(g) > 1:
                label = f"{len(selected)} of {len(g)} works, {label}"
            sh.add(
                f'<text x="{_fmt(x0)}" y="{_fmt(y + h - 2)}" class="cost">{escape(label)}</text>'
            )
