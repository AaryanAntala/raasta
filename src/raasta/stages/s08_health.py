"""S08 IRC:82 condition rating per segment (PLAN §8.5, Appendix A; task D5).

Quantities are percentages of the *imaged* carriageway area, so partial coverage does not bias
them. The per-parameter rating follows IRC:82-2015 Table 5.1 (highways) thresholds with a linear
interpolation inside each band, truncated to one decimal (reverse-engineered from the Appendix-4
worked example; it reproduces six of its seven rows, the rut-depth row prints 1.3 where it gives
1.2). Only parameters observable from imagery are rated (cracking, ravelling, potholes, patching).

* ``rating_irc_norm`` (primary): sum(w*r) / sum(w) over assessed parameters.
* ``rating_irc_published``: mean of (w*r) over assessed parameters, as in Appendix 4.
* ``band``: from the norm rounded to one decimal: <= 1.0 Poor, <= 2.0 Fair, else Good.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pandas as pd

from raasta.core.config import IRC_PARAMS, Config
from raasta.core.contracts import columns
from raasta.core.stage import RunContext, Stage
from raasta.models.registry import blind_classes


def _truncate1(x: float) -> float:
    return math.floor(x * 10.0 + 1e-9) / 10.0


def param_rating(x: float, poor_above: float, good_below: float) -> float:
    """IRC:82 rating of one distress quantity: 1.0 (Poor) .. 3.0 (Good), one decimal."""
    x = max(float(x), 0.0)
    if x > poor_above:
        r = 1.0
    elif x >= good_below:
        r = 1.0 + (poor_above - x) / (poor_above - good_below)
    else:
        r = 2.0 + (good_below - x) / good_below
    return _truncate1(r)


@dataclass(frozen=True)
class ParamResult:
    pct: float
    rating: float
    weight: float


@dataclass
class SegmentRating:
    params: dict[str, ParamResult] = field(default_factory=dict)
    norm: float | None = None
    published: float | None = None
    band: str | None = None

    @property
    def n_assessed(self) -> int:
        return len(self.params)


def band_of(norm: float, cfg: Config) -> str:
    b = cfg.irc82.bands
    r = round(norm, 1)
    if r <= b.poor_max.value:
        return "Poor"
    if r <= b.fair_max.value:
        return "Fair"
    return "Good"


def rate_segment(
    quantities: Mapping[str, float | None], cfg: Config, *, observable_only: bool = True
) -> SegmentRating:
    """Rate one segment from distress quantities (percent). Missing quantities are not rated."""
    table = cfg.irc82.highway
    res = SegmentRating()
    for name in IRC_PARAMS:
        q = quantities.get(name)
        spec = table[name]
        if q is None or (isinstance(q, float) and math.isnan(q)):
            continue
        if observable_only and not spec.observable_from_imagery:
            continue
        r = param_rating(q, spec.poor_above.value, spec.good_below.value)
        res.params[name] = ParamResult(float(q), r, spec.weight.value)
    if res.params:
        wsum = sum(p.weight for p in res.params.values())
        wr = [p.weight * p.rating for p in res.params.values()]
        res.norm = round(sum(wr) / wsum, 2)
        res.published = round(sum(wr) / len(wr), 2)
        res.band = band_of(res.norm, cfg)
    return res


def build_segment_distress(
    obs: pd.DataFrame, segments: pd.DataFrame, cfg: Config, blind: frozenset[str] = frozenset()
) -> pd.DataFrame:
    """One row per segment with quantities, bounds and the IRC:82 rating.

    A parameter fed only by classes in ``blind`` (the detectors cannot see them yet) is not assessed rather than
    counted as 0 %: an invisible distress must not make a road look better than it is.
    """
    param_of = cfg.taxonomy.irc82_parameter
    seen = [
        p
        for p in ("cracking", "ravelling", "potholes", "patching")
        if any(c not in blind for c, q in param_of.items() if q == p)
    ]
    d = obs[obs["kind"] == "distress"].copy()
    d["param"] = d["class_name"].map(param_of)
    seg_edges = segments["ch_start_m"].to_numpy()
    idx = np.clip(
        np.searchsorted(seg_edges, np.round(d["chainage_m"].to_numpy(), 3), side="right") - 1,
        0,
        len(segments) - 1,
    )
    d["seg_i"] = idx

    rows: list[dict[str, object]] = []
    for i, seg in enumerate(segments.itertuples(index=False)):
        base: dict[str, object] = {"segment_id": seg.segment_id}
        here = d[d["seg_i"] == i]
        area = float(seg.imaged_area_m2)
        quant: dict[str, tuple[float, float, float]] = {}
        if seg.assessable and area > 0:
            for p in seen:
                sub = here[(here["param"] == p) & here["extent_m2"].notna()]
                quant[p] = (
                    float(sub["extent_m2"].sum()) / area * 100.0,
                    float(sub["extent_lo_m2"].sum()) / area * 100.0,
                    float(sub["extent_hi_m2"].sum()) / area * 100.0,
                )
        mid = {k: v[0] for k, v in quant.items()}
        res = rate_segment(mid, cfg)
        lo_res = rate_segment({k: v[2] for k, v in quant.items()}, cfg)  # more distress: worse
        hi_res = rate_segment({k: v[1] for k, v in quant.items()}, cfg)
        for p in ("cracking", "ravelling", "potholes", "patching"):
            q = quant.get(p)
            base[f"{p}_pct"] = q[0] if q else np.nan
            base[f"{p}_lo"] = q[1] if q else np.nan
            base[f"{p}_hi"] = q[2] if q else np.nan
        eb = here[(here["class_name"] == "edge_break") & here["along_m"].notna()]
        base["edge_break_m"] = (
            float(eb["along_m"].sum()) if seg.assessable and "edge_break" not in blind else np.nan
        )
        base["rating_params"] = json.dumps(
            {
                k: {"pct": v.pct, "rating": v.rating, "weight": v.weight}
                for k, v in res.params.items()
            },
            sort_keys=True,
        )
        base["rating_irc_norm"] = res.norm if res.norm is not None else np.nan
        base["rating_irc_published"] = res.published if res.published is not None else np.nan
        base["rating_lo"] = lo_res.norm if lo_res.norm is not None else np.nan
        base["rating_hi"] = hi_res.norm if hi_res.norm is not None else np.nan
        base["band"] = res.band
        base["n_params_assessed"] = res.n_assessed
        rows.append(base)
    out = pd.DataFrame(rows)
    return pd.DataFrame(out[[c.name for c in columns("segment_distress")]])


class Health(Stage):
    id: ClassVar[str] = "S08"
    name: ClassVar[str] = "health"
    inputs: ClassVar[tuple[str, ...]] = ("observations", "segments")
    outputs: ClassVar[tuple[str, ...]] = ("segment_distress",)
    config_sections: ClassVar[tuple[str, ...]] = ("irc82", "taxonomy", "pipeline", "models")

    def run(self, ctx: RunContext) -> None:
        obs = ctx.read("observations")
        seg = ctx.read("segments")
        blind = blind_classes(ctx.cfg, ctx.corridor.imagery, ctx.corridor.lighting)
        if blind:
            ctx.log.info("not assessed (no trained detector yet): %s", sorted(blind))
        ctx.write(
            "segment_distress",
            build_segment_distress(pd.DataFrame(obs), pd.DataFrame(seg), ctx.cfg, blind),
        )
