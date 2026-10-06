"""S14 candidate works with cost, benefit and cost of waiting (PLAN §8.9, §8.14; task D10)."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from raasta.core.stage import RunContext, Stage
from raasta.economics.candidates import build_interventions
from raasta.forecast.inputs import as_of_date
from raasta.reporting.monsoon import monsoon_timing


class Interventions(Stage):
    id: ClassVar[str] = "S14"
    name: ClassVar[str] = "interventions"
    inputs: ClassVar[tuple[str, ...]] = (
        "segment_distress",
        "segment_drainage",
        "segments",
        "observations",
        "findings",
        "requirements",
        "geometry_features",
        "centreline",
    )
    outputs: ClassVar[tuple[str, ...]] = ("interventions", "interventions_monsoon")
    config_sections: ClassVar[tuple[str, ...]] = (
        "treatments",
        "costs",
        "safety",
        "forecast",
        "irc82",
        "pipeline",
    )
    code_modules: ClassVar[tuple[str, ...]] = (
        "raasta.economics.candidates",
        "raasta.economics.pavement",
        "raasta.economics.safety",
        "raasta.forecast.montecarlo",
        "raasta.forecast.hdm4",
        "raasta.forecast.rating",
        "raasta.forecast.inputs",
        "raasta.reporting.monsoon",
    )

    def run(self, ctx: RunContext) -> None:
        seed = int(ctx.rng("interventions").integers(2**31 - 1))
        args = (
            pd.DataFrame(ctx.read("segment_distress")),
            pd.DataFrame(ctx.read("segment_drainage")),
            pd.DataFrame(ctx.read("segments")),
            pd.DataFrame(ctx.read("observations")),
            pd.DataFrame(ctx.read("findings")),
            pd.DataFrame(ctx.read("requirements")),
            pd.DataFrame(ctx.read("geometry_features")),
            pd.DataFrame(ctx.read("centreline")),
            ctx.cfg,
            as_of_date(ctx.corridor, ctx.cfg),
            seed,
        )
        mmp = _rain_mmp(ctx)
        standard = build_interventions(*args, mmp=mmp)
        timing = monsoon_timing(args[9], ctx.cfg)
        monsoon = build_interventions(
            *args, horizon_months=timing["months_to_end"], scenario="pre_monsoon", mmp=mmp
        )
        ctx.log.info(
            "%d candidate works (%d must-do); pre-monsoon: %d (%d must-do)",
            len(standard),
            int(standard["must_do"].sum()) if len(standard) else 0,
            len(monsoon),
            int(monsoon["must_do"].sum()) if len(monsoon) else 0,
        )
        ctx.write("interventions", standard)
        ctx.write("interventions_monsoon", monsoon)


def _rain_mmp(ctx: RunContext) -> float | None:
    """Mean monthly rainfall at the corridor (ERA5 climatology; ``sources/climate.py``), or the configured fallback.
    The fixture corridor keeps the fallback, so its golden numbers do not depend on a web service."""
    if ctx.corridor.imagery == "fixture":
        return None
    from raasta.sources.climate import corridor_mmp

    mmp, source = corridor_mmp(
        pd.DataFrame(ctx.read("centreline")),
        ctx.run_dir.parent.parent,
        ctx.cfg.forecast.mmp_fallback_mm_per_month.value,
    )
    ctx.log.info("rainfall MMP %.1f mm/month (%s)", mmp, source)
    return mmp
