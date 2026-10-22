"""Putting works on a survey: the same place on the ground in that survey's own chainage.

Two surveys of one road rarely share a chainage: a dashcam drive starts where the driver started, a Mapillary
corridor where the corridor was cut. Works are therefore carried as longitude/latitude and projected onto each
survey's centreline. A work further than ``max_offset_m`` from that centreline is not on the road the survey
followed.

Sides and the direction of travel only mean the same thing when both surveys followed the road the same way.
``relative_direction`` compares the two centrelines; when they run opposite ways (the other carriageway of a dual
road, or a drive the other way along an undivided road) nothing is compared, because signs face one way and left
and right swap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from raasta.verify.config import VerifyConfig
from raasta.verify.survey import Survey

Relation = Literal["same", "opposite", "no_overlap"]
MIN_SHARED_SAMPLES = 3


@dataclass(frozen=True)
class Placement:
    """Where one work lies on one survey."""

    on_road: bool
    ch_from_m: float
    ch_to_m: float
    offset_m: float  # largest distance of the work's ends from this survey's centreline


def relative_direction(reference: Survey, target: Survey, vcfg: VerifyConfig) -> Relation:
    """Whether ``target`` follows ``reference``'s road in the same direction, the opposite one, or not at all."""
    if reference is target:
        return "same"
    step = vcfg.alignment_step_m
    ch = np.append(np.arange(0.0, reference.length_m, step), reference.length_m)
    tch, off, _ = target.locate_lonlat(reference.lonlat_at(ch))
    near = off <= vcfg.max_offset_m
    if near.sum() < MIN_SHARED_SAMPLES:
        return "no_overlap"
    t = tch[near]
    steps = np.diff(t)
    moving = steps[np.abs(steps) > 1e-6]
    if len(moving) == 0 or abs(float(t[-1] - t[0])) < step:
        return "no_overlap"  # the roads only touch (a crossing), they do not run together
    return "same" if float(np.sum(np.sign(moving))) > 0 else "opposite"


def place(works: pd.DataFrame, survey: Survey, vcfg: VerifyConfig) -> list[Placement]:
    """Each work's chainage range on ``survey`` (in the order of ``works``)."""
    if works.empty:
        return []
    ends = np.vstack(
        [
            works[["lon_from", "lat_from"]].to_numpy(dtype=float),
            works[["lon_to", "lat_to"]].to_numpy(dtype=float),
        ]
    )
    ch, off, _ = survey.locate_lonlat(ends)
    n = len(works)
    out: list[Placement] = []
    for i in range(n):
        a, b = float(ch[i]), float(ch[n + i])
        worst = float(max(off[i], off[n + i]))
        out.append(Placement(worst <= vcfg.max_offset_m, min(a, b), max(a, b), worst))
    return out
