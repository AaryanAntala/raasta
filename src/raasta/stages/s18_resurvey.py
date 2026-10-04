"""S18 re-survey list (PLAN §8.14 F16; task D13)."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from raasta.core.stage import RunContext, Stage
from raasta.forecast.inputs import as_of_date
from raasta.reporting.resurvey import build_resurvey


class Resurvey(Stage):
    id: ClassVar[str] = "S18"
    name: ClassVar[str] = "resurvey"
    inputs: ClassVar[tuple[str, ...]] = (
        "segments",
        "requirements",
        "findings",
        "images",
        "images_qc",
    )
    outputs: ClassVar[tuple[str, ...]] = ("resurvey",)
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline",)
    code_modules: ClassVar[tuple[str, ...]] = ("raasta.reporting.resurvey",)

    def run(self, ctx: RunContext) -> None:
        out = build_resurvey(
            pd.DataFrame(ctx.read("segments")),
            pd.DataFrame(ctx.read("requirements")),
            pd.DataFrame(ctx.read("findings")),
            pd.DataFrame(ctx.read("images")),
            pd.DataFrame(ctx.read("images_qc")),
            as_of_date(ctx.corridor, ctx.cfg),
            ctx.cfg,
        )
        ctx.log.info("%d re-survey stretches, %.0f m in total", len(out), out["length_m"].sum())
        ctx.write("resurvey", out)
