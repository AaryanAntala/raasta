"""S12 compliance requirements: what should exist, where (PLAN §8.8; task D8)."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from raasta.core.stage import RunContext, Stage
from raasta.rules.engine import generate_requirements


class Requirements(Stage):
    id: ClassVar[str] = "S12"
    name: ClassVar[str] = "requirements"
    inputs: ClassVar[tuple[str, ...]] = ("geometry_features", "segments", "centreline")
    outputs: ClassVar[tuple[str, ...]] = ("requirements",)
    config_sections: ClassVar[tuple[str, ...]] = ("rules", "pipeline")
    code_modules: ClassVar[tuple[str, ...]] = ("raasta.rules.engine", "raasta.rules.expr")

    def run(self, ctx: RunContext) -> None:
        centre = ctx.read("centreline")
        maxspeed = centre["maxspeed_kmh"].iloc[0]
        hclass = str(centre["highway_class"].iloc[0])
        v_design = (
            float(maxspeed)
            if pd.notna(maxspeed)
            else ctx.cfg.pipeline.geometry.design_speed_kmh[hclass].value
        )
        req = generate_requirements(
            pd.DataFrame(ctx.read("geometry_features")),
            pd.DataFrame(ctx.read("segments")),
            ctx.cfg,
            v_design,
        )
        ctx.write("requirements", req)
