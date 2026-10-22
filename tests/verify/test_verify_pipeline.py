"""Works verification on real pipeline output: the synthetic corridor's plan, a simulated re-survey after the works
(in memory and as a second run on disk) and the command line."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

from raasta.core.artefacts import read_artefact, write_artefact
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.stages import build_registry
from raasta.verify import (
    VerifyConfig,
    load_survey,
    verify_works,
    works_from_interventions,
    works_from_plan,
)
from raasta.verify.__main__ import main
from raasta.verify.survey import Survey

C = "synthetic"


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def vcfg(cfg: Config) -> VerifyConfig:
    return VerifyConfig.from_config(cfg)


@pytest.fixture(scope="module")
def data_dir(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("data")
    RunManager(d, build_registry(), cfg, C).execute()
    return d


@pytest.fixture(scope="module")
def run_dir(data_dir: Path) -> Path:
    (run,) = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    return run


@pytest.fixture
def survey(run_dir: Path, cfg: Config) -> Survey:
    return load_survey(run_dir, cfg)


@pytest.fixture(scope="module")
def plan(run_dir: Path, cfg: Config) -> str:
    """The top-budget standard plan: every justified work. Its id carries the budget, which follows the unit rates
    in ``configs/``, so it is looked up rather than written here."""
    plans = load_survey(run_dir, cfg).plans
    assert plans is not None
    return max(
        (p for p in plans["plan_id"] if p.startswith("plan_standard_")),
        key=lambda p: int(p.rsplit("_", 1)[1]),
    )


def tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(d)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------
# simulating the works on the later survey
# --------------------------------------------------------------------------------------------
def _with(obs: pd.DataFrame, template: str, rows: list[dict]) -> pd.DataFrame:
    """``obs`` plus new rows copied from observation ``template`` with the given fields."""
    base = obs[obs["obs_id"] == template].iloc[0].to_dict()
    new = [{**base, **r, "best_image_id": f"later_{r['obs_id']}"} for r in rows]
    out = pd.concat([obs, pd.DataFrame(new)], ignore_index=True)
    return (
        gpd.GeoDataFrame(out, geometry="geometry", crs=obs.crs)
        if isinstance(obs, gpd.GeoDataFrame)
        else out
    )


def works_done(obs: pd.DataFrame) -> pd.DataFrame:
    """The synthetic road after some of the plan's works (see ``EXPECTED``)."""
    sign = obs[obs["class_name"] == "traffic_sign"]["obs_id"].iloc[0]
    o = obs.copy()
    # faded markings at 30 and 90 m repainted (150 m left as it was); potholes at 230-264 m patched
    o = o[~((o["class_name"] == "marking_faded") & (o["chainage_m"] < 100))]
    o = o[~((o["class_name"] == "pothole") & o["chainage_m"].between(200, 300))]
    # the school sign replaced, the damaged left barrier repaired
    o.loc[(o["class_name"] == "traffic_sign") & (o["sign_type"] == "school_ahead"), "condition"] = (
        "ok"
    )
    o.loc[(o["class_name"] == "crash_barrier") & (o["side"] == "L"), "condition"] = "ok"
    new = [
        {"obs_id": "n_rb", "chainage_m": 190.0, "side": "L", "sign_type": "reverse_bend", "condition": "ok"},
        {"obs_id": "n_cl", "chainage_m": 420.0, "side": "L", "sign_type": "curve_left", "condition": "ok"},
        *({"obs_id": f"n_chl{i}", "chainage_m": 360.0 + 25 * i, "side": "L", "sign_type": "chevron", "condition": "ok"} for i in range(6)),
        *({"obs_id": f"n_chr{i}", "chainage_m": 600.0 + 20 * i, "side": "R", "sign_type": "chevron", "condition": "ok"} for i in range(3)),
    ]  # fmt: skip
    return _with(o.reset_index(drop=True), sign, new)


EXPECTED = {
    "iv_00000": "done",  # markings 0-100 m repainted
    "iv_00001": "not_done",  # markings 100-200 m still faded
    "iv_00002": "done",  # reverse-bend sign put up (the curve-right sign already there does not count)
    "iv_00003": "done",  # curve-left sign
    "iv_00004": "done",  # 6 chevrons on the left
    "iv_00005": "not_done",  # no delineators put up
    "iv_00006": "partly_done",  # 3 of 5 chevrons on the right
    "iv_00007": "not_done",
    "iv_00008": "not_done",  # junction sign not put up
    "iv_00009": "done",  # school sign replaced
    "iv_00010": "done",  # barrier repaired
    "iv_00011": "not_done",
    "iv_00012": "not_done",
    "iv_00015": "done",  # potholes patched
    "iv_00025": "not_assessable",  # crack sealing
}


def later_survey(survey: Survey, run_dir: Path, cfg: Config) -> Survey:
    after = load_survey(run_dir, cfg)
    after.name = "later"
    after.observations = works_done(after.observations)
    assert after.captured_from is not None and after.captured_to is not None
    after.captured_from += pd.Timedelta(days=365)
    after.captured_to += pd.Timedelta(days=365)
    return after


# --------------------------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------------------------
def test_load_survey(survey: Survey, run_dir: Path, plan: str) -> None:
    assert survey.corridor_id == C and survey.name == run_dir.name
    assert survey.length_m == pytest.approx(2200, abs=1)
    assert survey.blind == frozenset()  # the fixture's detections cover every class
    assert survey.sign_types_known
    assert survey.captured_from is not None and survey.captured_from <= survey.captured_to
    assert set(survey.interventions) == {"standard", "pre_monsoon"}
    assert survey.plans is not None and plan in set(survey.plans["plan_id"])


def test_load_survey_rejects_a_folder_that_is_not_a_run(tmp_path: Path, cfg: Config) -> None:
    with pytest.raises(FileNotFoundError, match="not a run directory"):
        load_survey(tmp_path, cfg)


def test_config_values_come_from_the_pipeline(cfg: Config, vcfg: VerifyConfig) -> None:
    assert vcfg.tolerance_m == cfg.pipeline.matching.tolerance_m
    assert vcfg.min_coverage == cfg.pipeline.matching.min_window_coverage
    assert vcfg.z_max_m == cfg.pipeline.projection.z_max_m
    assert vcfg.barrier_unit_m == cfg.treatments.quantities.barrier_unit_length_m.value
    assert set(vcfg.catalogue) == {t.code for t in cfg.treatments.treatments}
    assert VerifyConfig.from_config(cfg, max_offset_m=5.0).max_offset_m == 5.0


def test_works_from_plan(survey: Survey, vcfg: VerifyConfig, plan: str) -> None:
    w = works_from_plan(survey, plan, vcfg).set_index("work_id")
    assert survey.plans is not None
    chosen = survey.plans.set_index("plan_id").loc[plan]
    assert list(w.index) == sorted(chosen["selected_iv_ids"])
    iv = survey.interventions["standard"].set_index("iv_id")
    assert w["amount_inr"].sum() == pytest.approx(iv.loc[list(w.index), "cost_inr"].sum())
    # works carry the requirement's window, side and sign type (all works: a plan holds what its budget buys)
    w = works_from_interventions(survey, None, "standard", vcfg).set_index("work_id")
    r = w.loc["iv_00002"]
    assert (r["ref_ch_from_m"], r["ref_ch_to_m"], r["side"], r["sign_type"]) == (
        155.0,
        220.0,
        "L",
        "reverse_bend",
    )
    r = w.loc["iv_00004"]
    assert (r["treatment_code"], r["sign_type"], r["side"], r["claimed_qty"]) == (
        "CHEVRON_SET",
        "chevron",
        "L",
        6.0,
    )
    r = w.loc["iv_00010"]
    assert (r["treatment_code"], r["ref_ch_from_m"], r["ref_ch_to_m"], r["side"]) == (
        "BARRIER_REPAIR",
        1675.0,
        1700.0,
        "L",
    )
    r = w.loc["iv_00015"]
    assert (r["treatment_code"], r["ref_ch_from_m"], r["ref_ch_to_m"]) == (
        "POTHOLE_PATCH",
        200.0,
        300.0,
    )
    assert pd.isna(r["side"])


def test_drain_works_take_the_blocked_side(survey: Survey, vcfg: VerifyConfig) -> None:
    w = works_from_interventions(survey, None, "pre_monsoon", vcfg)
    drains = w[w["treatment_code"] == "DRAIN_CLEAR"].set_index("ref_ch_from_m")["side"].to_dict()
    assert drains == {500.0: "L", 800.0: "R", 1600.0: "R"}


def test_unknown_plan_and_works(survey: Survey, vcfg: VerifyConfig) -> None:
    with pytest.raises(KeyError, match=r"stored plans: .*plan_standard_"):
        works_from_plan(survey, "plan_nope", vcfg)
    with pytest.raises(KeyError, match="iv_99999"):
        works_from_interventions(survey, ["iv_00000", "iv_99999"], "standard", vcfg)


@pytest.mark.parametrize("scenario", ["standard", "pre_monsoon"])
def test_a_survey_never_confirms_its_own_works(
    survey: Survey, run_dir: Path, cfg: Config, vcfg: VerifyConfig, scenario: str
) -> None:
    """Every candidate work answers a defect the survey saw, so the same survey can never show it done."""
    w = works_from_interventions(survey, None, scenario, vcfg)
    again = load_survey(run_dir, cfg)
    res = verify_works(w, survey, again, vcfg)
    assert len(res.table) == len(w) > 20
    assert set(res.table["verdict"]) <= {"not_done", "not_assessable"}, res.table[
        ["work_id", "verdict", "reason"]
    ]
    assert any("not after the earlier survey" in m for m in res.warnings)
    # surface works on a clean surface cannot be judged, crack sealing never
    na = res.table[res.table["verdict"] == "not_assessable"]
    assert set(na["treatment_code"]) <= {"CRACK_SEAL", "MICRO_SURF"}


def test_simulated_works(survey: Survey, run_dir: Path, cfg: Config, vcfg: VerifyConfig) -> None:
    # the works are named, not taken from a stored plan: which works a budget buys follows the unit rates
    after = later_survey(survey, run_dir, cfg)
    res = verify_works(
        works_from_interventions(survey, sorted(EXPECTED), "standard", vcfg), survey, after, vcfg
    )
    got = dict(zip(res.table["work_id"], res.table["verdict"], strict=True))
    assert got == EXPECTED, res.table[
        ["work_id", "treatment_code", "verdict", "reason"]
    ].to_string()
    assert not res.warnings
    t = res.table.set_index("work_id")
    assert t.loc["iv_00002", "evidence_image_ids"] == ["later_n_rb"]
    assert t.loc["iv_00006", "measured_count"] == 3 and t.loc["iv_00006", "baseline_count"] == 0
    assert t.loc["iv_00015", "baseline_qty"] > 0 and t.loc["iv_00015", "measured_qty"] == 0
    s = res.summary
    assert s["by_verdict"]["done"] == 7 and s["works"] == 15
    done_amount = sum(float(t.loc[k, "amount_inr"]) for k, v in EXPECTED.items() if v == "done")
    assert s["amount_inr_by_verdict"]["done"] == pytest.approx(done_amount, abs=0.01)


def write_later_run(data_dir: Path, run_dir: Path) -> str:
    """A copy of the run with the works done, as a second run on disk."""
    later_id = f"{run_dir.name}_later"
    dst = data_dir / "runs" / later_id
    if not dst.exists():
        shutil.copytree(run_dir, dst)
        stage_dir = dst / build_registry().producer("observations").dirname
        write_artefact(
            "observations", works_done(read_artefact("observations", stage_dir)), stage_dir
        )
        meta = json.loads((dst / "_run.json").read_text(encoding="utf-8"))
        meta["run_id"] = later_id
        (dst / "_run.json").write_text(json.dumps(meta), encoding="utf-8")
    return later_id


def test_command_line_on_two_runs(
    data_dir: Path, run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], plan: str
) -> None:
    later_id = write_later_run(data_dir, run_dir)
    before_hash = (tree_hash(run_dir), tree_hash(data_dir / "runs" / later_id))
    out = tmp_path / "out"
    code = main(
        [
            "--data-dir",
            str(data_dir),
            "--before",
            run_dir.name,
            "--after",
            later_id,
            "--plan",
            plan,
            "--out",
            str(out),
        ]
    )
    assert code == 0
    csv = pd.read_csv(out / "work_verification.csv")
    assert set(csv["work_id"]) <= set(
        EXPECTED
    )  # the plan's works are some of the synthetic road's works
    want = {k: EXPECTED[k] for k in csv["work_id"]}
    n = {
        v: sum(x == v for x in want.values())
        for v in ("done", "partly_done", "not_done", "not_assessable")
    }
    printed = capsys.readouterr()
    assert (
        f"{len(want)} works: {n['done']} done, {n['partly_done']} partly done, {n['not_done']} not done, "
        f"0 already present, {n['not_assessable']} not assessable" in printed.out
    )
    assert (
        "not after the earlier survey" in printed.err
    )  # the copied run keeps the earlier capture dates
    assert dict(zip(csv["work_id"], csv["verdict"], strict=True)) == want
    assert csv.set_index("work_id").loc["iv_00002", "evidence_image_ids"] == "later_n_rb"
    doc = json.loads((out / "work_verification.json").read_text(encoding="utf-8"))
    assert doc["summary"]["by_verdict"]["done"] == n["done"] and len(doc["works"]) == len(want)
    assert doc["works"][0]["evidence_image_ids"] is not None
    json.dumps(doc, allow_nan=False)  # strict JSON: no NaN
    # verification only reads the runs
    assert (tree_hash(run_dir), tree_hash(data_dir / "runs" / later_id)) == before_hash


def test_command_line_with_claims(
    data_dir: Path, run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    later_id = write_later_run(data_dir, run_dir)
    bill = tmp_path / "bill.csv"
    bill.write_text(
        "work_id,treatment_code,qty,ch_from_m,ch_to_m,side,sign_type,amount_inr\n"
        'B-1,sign install,1,10155,10220,L,reverse_bend,"5,126"\n'
        'B-2,DELINEATOR_SET,8,10400,10520,L,,"19,200"\n',
        encoding="utf-8",
    )
    args = [
        "--data-dir",
        str(data_dir),
        "--before",
        run_dir.name,
        "--after",
        later_id,
        "--claims",
        str(bill),
    ]
    assert main([*args, "--chainage-offset", "10000", "--out", str(tmp_path / "o")]) == 0
    csv = pd.read_csv(tmp_path / "o" / "work_verification.csv").set_index("work_id")
    assert csv.loc["B-1", "verdict"] == "done" and csv.loc["B-2", "verdict"] == "not_done"
    assert csv.loc["B-1", "amount_inr"] == 5126
    # without the offset the chainages lie beyond the road: the whole file is refused
    assert main([*args, "--out", str(tmp_path / "o2")]) == 2
    assert "outside the surveyed road" in capsys.readouterr().err
    assert not (tmp_path / "o2").exists()


def test_command_line_unknown_run(data_dir: Path) -> None:
    with pytest.raises(SystemExit, match="run not found"):
        main(
            [
                "--data-dir",
                str(data_dir),
                "--before",
                "nope",
                "--after",
                "nope",
                "--plan",
                "plan_standard_1",
            ]
        )
