"""Works verification: was the work on a plan or a contractor's bill actually done?

A self-contained module that reads two finished pipeline runs (an earlier survey, the later re-survey) and the
works to check, and says for each work: done, partly done, not done, already there before, or not assessable,
with what was measured and the photos behind it. It writes nothing into the runs and changes no pipeline stage;
``docs/works_verification.md`` describes how to wire it in as a stage and an API route.

Typical use::

    cfg = load_config(default_config_dir(), extra_corridor_dir=data / "corridors")
    vcfg = VerifyConfig.from_config(cfg)
    before, after = load_survey(run_a, cfg), load_survey(run_b, cfg)
    works = works_from_plan(before, "plan_standard_150140", vcfg)    # or works_from_claims(csv, before, vcfg)
    result = verify_works(works, before, after, vcfg)
    write_report(result, out_dir)

or ``python -m raasta.verify --before RUN_A --after RUN_B --plan PLAN_ID``.
"""

from raasta.verify.check import VERDICTS, Verification, judge, verify_works
from raasta.verify.config import WORK_TYPES, VerifyConfig
from raasta.verify.report import write_report
from raasta.verify.survey import Survey, load_survey
from raasta.verify.works import (
    WORK_COLUMNS,
    works_from_claims,
    works_from_interventions,
    works_from_plan,
)

__all__ = [
    "VERDICTS",
    "WORK_COLUMNS",
    "WORK_TYPES",
    "Survey",
    "Verification",
    "VerifyConfig",
    "judge",
    "load_survey",
    "verify_works",
    "works_from_claims",
    "works_from_interventions",
    "works_from_plan",
    "write_report",
]
