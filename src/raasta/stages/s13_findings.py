"""S13 compliance findings: requirements compared with observations (PLAN §8.8; task D8)."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from raasta.core.stage import RunContext, Stage
from raasta.models.registry import blind_classes, sign_types_known
from raasta.rules.engine import match_requirements


class Findings(Stage):
    id: ClassVar[str] = "S13"
    name: ClassVar[str] = "findings"
    inputs: ClassVar[tuple[str, ...]] = ("requirements", "observations", "images_qc")
    outputs: ClassVar[tuple[str, ...]] = ("findings",)
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline", "models")
    code_modules: ClassVar[tuple[str, ...]] = ("raasta.rules.engine", "raasta.rules.expr")

    def run(self, ctx: RunContext) -> None:
        out = match_requirements(
            ctx.read("requirements"),
            pd.DataFrame(ctx.read("observations")),
            ctx.read("images_qc"),
            ctx.cfg,
            blind=blind_classes(ctx.cfg, ctx.corridor.imagery, ctx.corridor.lighting),
            sign_types_known=sign_types_known(pd.DataFrame(ctx.read("observations"))),
        )
        counts = out["finding_type"].value_counts().to_dict()
        ctx.log.info("findings: %s", counts)
        ctx.write("findings", out)
