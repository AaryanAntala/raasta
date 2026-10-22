"""``python -m raasta.verify``: verify works between two finished runs and write the report.

Examples::

    python -m raasta.verify --before <run_id> --after <run_id> --plan plan_standard_150140
    python -m raasta.verify --before <run_id> --after <run_id> --claims bill.csv --chainage-offset 12000
    python -m raasta.verify --before <run_id> --after <run_id> --all-works

A run is given by its folder or by its id under ``<data dir>/runs``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from raasta.core.config import default_config_dir, load_config
from raasta.core.paths import data_dir
from raasta.verify.check import VERDICTS, verify_works
from raasta.verify.config import VerifyConfig
from raasta.verify.report import write_report
from raasta.verify.survey import load_survey
from raasta.verify.works import works_from_claims, works_from_interventions, works_from_plan


def _run_dir(arg: str, data: Path) -> Path:
    p = Path(arg)
    if (p / "_run.json").exists():
        return p
    q = data / "runs" / arg
    if (q / "_run.json").exists():
        return q
    raise SystemExit(
        f"run not found: {arg} (neither a run folder nor a run id under {data / 'runs'})"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m raasta.verify", description=__doc__.splitlines()[0]
    )
    ap.add_argument(
        "--before",
        required=True,
        help="earlier run (folder or run id): where the works were planned",
    )
    ap.add_argument(
        "--after", required=True, help="later run (folder or run id): the re-survey after the works"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--plan", help="a stored plan of the earlier run, e.g. plan_standard_150140")
    src.add_argument("--claims", type=Path, help="CSV of claimed works (see raasta.verify.works)")
    src.add_argument(
        "--all-works", action="store_true", help="every candidate work of the earlier run"
    )
    ap.add_argument(
        "--scenario",
        default="standard",
        choices=["standard", "pre_monsoon"],
        help="with --all-works",
    )
    ap.add_argument(
        "--claims-on-after",
        action="store_true",
        help="claim chainages are on the later run (no earlier survey to compare with)",
    )
    ap.add_argument(
        "--chainage-offset", type=float, default=0.0, help="project chainage (m) at the run's start"
    )
    ap.add_argument(
        "--allow-unknown-codes", action="store_true", help="keep claim items photos cannot check"
    )
    ap.add_argument(
        "--compare-across-cameras",
        action="store_true",
        help="judge crack, pothole and marking works even when the two surveys used different cameras",
    )
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--config-dir", type=Path, default=None)
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output folder (default: <data dir>/verification/<before>__<after>)",
    )
    args = ap.parse_args(argv)

    data = data_dir(args.data_dir)
    corridors = data / "corridors"
    cfg = load_config(
        args.config_dir or default_config_dir(), corridors if corridors.is_dir() else None
    )
    vcfg = VerifyConfig.from_config(cfg, compare_across_cameras=args.compare_across_cameras)
    before = load_survey(_run_dir(args.before, data), cfg)
    after = load_survey(_run_dir(args.after, data), cfg)

    reference = before
    if args.plan:
        works = works_from_plan(before, args.plan, vcfg)
    elif args.all_works:
        works = works_from_interventions(before, None, args.scenario, vcfg)
    else:
        reference = after if args.claims_on_after else before
        claims = pd.read_csv(args.claims, dtype=str, keep_default_na=False)
        try:
            works = works_from_claims(
                claims,
                reference,
                vcfg,
                chainage_offset_m=args.chainage_offset,
                allow_unknown_codes=args.allow_unknown_codes,
            )
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2

    result = verify_works(works, reference, after, vcfg)
    out = args.out or data / "verification" / f"{before.name}__{after.name}"
    csv_path, json_path = write_report(result, out)
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    s = result.summary
    print(
        f"{s['works']} works: "
        + ", ".join(f"{s['by_verdict'][v]} {v.replace('_', ' ')}" for v in VERDICTS)
    )
    print(f"wrote {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
