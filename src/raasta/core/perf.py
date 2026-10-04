"""Stage timing report against the PLAN §7 budgets (``raasta perf``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from raasta.core.config import Config
from raasta.core.run import MANIFEST, StageRegistry


@dataclass(frozen=True)
class PerfRow:
    stage_id: str
    name: str
    ran: bool
    seconds: float
    rows: int
    budget_s: float | None

    @property
    def within(self) -> bool | None:
        if not self.ran or self.budget_s is None:
            return None
        return self.seconds <= self.budget_s


@dataclass(frozen=True)
class GroupRow:
    name: str
    stages: tuple[str, ...]
    n_ran: int
    seconds: float
    budget_s: float

    @property
    def within(self) -> bool | None:
        return None if self.n_ran == 0 else self.seconds <= self.budget_s


def perf_report(
    run_dir: Path, registry: StageRegistry, cfg: Config
) -> tuple[list[PerfRow], list[GroupRow]]:
    budgets = cfg.pipeline.perf_budgets
    rows: list[PerfRow] = []
    for stage in registry:
        f = run_dir / stage.dirname / MANIFEST
        if f.exists():
            man = json.loads(f.read_text(encoding="utf-8"))
            n = sum(int(o.get("rows", 0)) for o in man["outputs"].values())
            rows.append(
                PerfRow(
                    stage.id,
                    stage.name,
                    True,
                    float(man["seconds"]),
                    n,
                    budgets.stage_s.get(stage.id),
                )
            )
        else:
            rows.append(PerfRow(stage.id, stage.name, False, 0.0, 0, budgets.stage_s.get(stage.id)))
    by_id = {r.stage_id: r for r in rows}
    groups: list[GroupRow] = []
    for gname, g in budgets.groups.items():
        members = [by_id[s] for s in g.stages if s in by_id and by_id[s].ran]
        groups.append(
            GroupRow(
                gname, tuple(g.stages), len(members), sum(m.seconds for m in members), g.budget_s
            )
        )
    return rows, groups


def format_perf(rows: list[PerfRow], groups: list[GroupRow]) -> str:
    def flag(v: bool | None) -> str:
        return "-" if v is None else ("ok" if v else "OVER")

    lines = [f"{'stage':<6} {'name':<14} {'seconds':>9} {'rows':>9} {'budget_s':>9}  status"]
    for r in rows:
        budget = f"{r.budget_s:.0f}" if r.budget_s is not None else "-"
        secs = f"{r.seconds:.2f}" if r.ran else "not run"
        lines.append(
            f"{r.stage_id:<6} {r.name:<14} {secs:>9} {r.rows:>9} {budget:>9}  {flag(r.within)}"
        )
    if groups:
        lines.append("")
        lines.append(f"{'group':<14} {'ran':>4} {'seconds':>9} {'budget_s':>9}  status")
        for g in groups:
            lines.append(
                f"{g.name:<14} {g.n_ran:>4} {g.seconds:>9.2f} {g.budget_s:>9.0f}  {flag(g.within)}"
            )
    return "\n".join(lines)
