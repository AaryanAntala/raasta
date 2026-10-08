"""S13 compliance findings: requirements compared with observations (PLAN §8.8; task D8)."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from raasta.core.stage import RunContext, Stage
from raasta.models.registry import blind_classes, sign_types_known
from raasta.rules.distress import distress_findings
from raasta.rules.engine import match_requirements


class Findings(Stage):
    id: ClassVar[str] = "S13"
    name: ClassVar[str] = "findings"
    inputs: ClassVar[tuple[str, ...]] = (
        "requirements",
        "observations",
        "images_qc",
        "segment_distress",
        "segments",
    )
    outputs: ClassVar[tuple[str, ...]] = ("findings",)
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline", "models", "irc82")
    code_modules: ClassVar[tuple[str, ...]] = (
        "raasta.rules.engine",
        "raasta.rules.expr",
        "raasta.rules.distress",
    )

    def run(self, ctx: RunContext) -> None:
        out = match_requirements(
            ctx.read("requirements"),
            pd.DataFrame(ctx.read("observations")),
            ctx.read("images_qc"),
            ctx.cfg,
            blind=blind_classes(ctx.cfg, ctx.corridor.imagery, ctx.corridor.lighting),
            sign_types_known=sign_types_known(pd.DataFrame(ctx.read("observations"))),
        )
        out = add_distress(out, ctx)
        counts = out["finding_type"].value_counts().to_dict()
        ctx.log.info("findings: %s", counts)
        ctx.write("findings", out)


def add_distress(gaps: pd.DataFrame, ctx: RunContext) -> pd.DataFrame:
    """Add pavement-distress findings to the asset findings and number them all in chainage order."""
    rows = distress_findings(
        pd.DataFrame(ctx.read("observations")),
        pd.DataFrame(ctx.read("segment_distress")),
        pd.DataFrame(ctx.read("segments")),
        ctx.cfg,
        blind_classes(ctx.cfg, ctx.corridor.imagery, ctx.corridor.lighting),
    )
    if not rows:
        return gaps
    out = pd.concat([gaps.drop(columns="finding_id"), pd.DataFrame(rows)], ignore_index=True)
    out = out.sort_values(["chainage_m", "rule_id", "req_id"], na_position="last").reset_index(
        drop=True
    )
    out.insert(0, "finding_id", [f"fnd_{i:05d}" for i in range(len(out))])
    return out[list(gaps.columns)] if len(gaps.columns) else out
