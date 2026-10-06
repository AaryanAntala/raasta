"""S10 deterioration forecast (PLAN §8.6; task D9)."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from raasta.core.stage import RunContext, Stage, StageError
from raasta.forecast.inputs import as_of_date, build_inputs
from raasta.forecast.montecarlo import simulate, summarise
from raasta.reporting.monsoon import build_monsoon_readiness


class Forecast(Stage):
    id: ClassVar[str] = "S10"
    name: ClassVar[str] = "forecast"
    inputs: ClassVar[tuple[str, ...]] = ("segment_distress", "segment_drainage", "centreline")
    outputs: ClassVar[tuple[str, ...]] = ("forecast", "monsoon_readiness")
    config_sections: ClassVar[tuple[str, ...]] = ("forecast", "irc82", "pipeline")
    code_modules: ClassVar[tuple[str, ...]] = (
        "raasta.forecast.hdm4",
        "raasta.forecast.montecarlo",
        "raasta.forecast.horizons",
        "raasta.forecast.rating",
        "raasta.forecast.inputs",
        "raasta.reporting.monsoon",
    )

    def run(self, ctx: RunContext) -> None:
        distress = pd.DataFrame(ctx.read("segment_distress"))
        centreline = pd.DataFrame(ctx.read("centreline"))
        hc = str(centreline["highway_class"].iloc[0])
        if hc not in ctx.cfg.forecast.snp_prior:
            raise StageError(
                self.id, f"no forecast priors for highway class {hc!r} (configs/forecast.yaml)"
            )
        as_of = as_of_date(ctx.corridor, ctx.cfg)
        inp, horizons_m = build_inputs(
            distress,
            pd.DataFrame(ctx.read("segment_drainage")),
            centreline,
            as_of,
            ctx.cfg,
            mmp=_rain_mmp(ctx),
        )
        if not inp.segment_ids:
            ctx.warn("no assessable segments: empty forecast")
        sim = simulate(inp, ctx.cfg, ctx.rng("forecast"))
        forecast = summarise(sim, inp.segment_ids, horizons_m, ctx.cfg)
        ctx.write("forecast", forecast)
        drainage = pd.DataFrame(ctx.read("segment_drainage"))
        ctx.write(
            "monsoon_readiness", build_monsoon_readiness(forecast, distress, drainage, ctx.cfg)
        )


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
