"""Tests for the stage registry, run manager, caching and CLI (task A4, PLAN §5.2, §7)."""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from raasta.cli import app
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.perf import format_perf, perf_report
from raasta.core.run import (
    LAST_EXECUTION,
    MANIFEST,
    RunError,
    RunManager,
    StageRegistry,
    sha256_file,
)
from raasta.core.stage import RunContext, Stage, StageError
from tests.helpers import sample_frame

COUNTS: Counter[str] = Counter()
FLAGS: dict[str, bool] = {"boom": False}


# ---- toy stages built on real contracts -----------------------------------------------------
class Ingest(Stage):
    id = "S01"
    name = "ingest"
    outputs = ("images", "images_qc")
    config_sections = ("pipeline",)

    def run(self, ctx: RunContext) -> None:
        COUNTS[self.id] += 1
        ctx.write("images", sample_frame("images"))
        ctx.write("images_qc", sample_frame("images_qc"))


class Blur(Stage):
    id = "S02"
    name = "blur"
    inputs = ("images",)
    outputs = ("blur_log",)

    def run(self, ctx: RunContext) -> None:
        COUNTS[self.id] += 1
        images = ctx.read("images")
        log = sample_frame("blur_log", n=len(images))
        log["image_id"] = images["image_id"].to_list()
        ctx.write("blur_log", log)


class Detect(Stage):
    id = "S03"
    name = "detect"
    inputs = ("blur_log",)
    outputs = ("detections",)
    config_sections = ("forecast",)

    def run(self, ctx: RunContext) -> None:
        COUNTS[self.id] += 1
        ctx.read("blur_log")
        det = sample_frame("detections")
        det["score"] = ctx.cfg.forecast.draws / 1000  # output depends on one config value only
        ctx.write("detections", det)


class Project(Stage):
    id = "S04"
    name = "project"
    inputs = ("detections",)
    outputs = ("projections",)

    def run(self, ctx: RunContext) -> None:
        COUNTS[self.id] += 1
        det = ctx.read("detections")
        proj = sample_frame("projections", n=len(det))
        proj["det_id"] = det["det_id"].to_list()
        ctx.write("projections", proj)


def toy_registry() -> StageRegistry:
    return StageRegistry([Ingest(), Blur(), Detect(), Project()])


@pytest.fixture(autouse=True)
def _reset() -> None:
    COUNTS.clear()
    FLAGS["boom"] = False


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def cfg_dir(tmp_path: Path) -> Path:
    dst = tmp_path / "configs"
    shutil.copytree(default_config_dir(), dst)
    return dst


def _edit(path: Path, mutate) -> None:  # type: ignore[no-untyped-def]
    d = yaml.safe_load(path.read_text())
    mutate(d)
    path.write_text(yaml.safe_dump(d, sort_keys=False))


def manager(cfg: Config, data_dir: Path, run_id: str | None = None) -> RunManager:
    return RunManager(data_dir, toy_registry(), cfg, "synthetic", run_id=run_id)


# ---- registry --------------------------------------------------------------------------------
def test_registry_topological_order() -> None:
    reg = StageRegistry([Project(), Detect(), Blur(), Ingest()])  # given out of order
    assert reg.ids() == ["S01", "S02", "S03", "S04"]
    assert reg.upstream("S04") == {"S01", "S02", "S03"}
    assert reg.downstream("S02") == {"S03", "S04"}
    assert reg.producer("images").id == "S01"
    assert len(reg) == 4


def test_registry_validation_errors() -> None:
    class Rival(Stage):
        id = "S02"
        name = "rival"
        outputs = ("images",)

        def run(self, ctx: RunContext) -> None: ...

    class BadId(Stage):
        id = "X1"
        name = "x"

        def run(self, ctx: RunContext) -> None: ...

    class NoContract(Stage):
        id = "S09"
        name = "nc"
        outputs = ("not_a_contract",)

        def run(self, ctx: RunContext) -> None: ...

    class UnknownInput(Stage):
        id = "S09"
        name = "ui"
        inputs = ("images",)

        def run(self, ctx: RunContext) -> None: ...

    class BadSection(Stage):
        id = "S09"
        name = "bs"
        config_sections = ("nonsense",)

        def run(self, ctx: RunContext) -> None: ...

    class SelfRead(Stage):
        id = "S09"
        name = "sr"
        inputs = ("detections",)
        outputs = ("detections",)

        def run(self, ctx: RunContext) -> None: ...

    class CycleA(Stage):
        id = "S07"
        name = "a"
        inputs = ("blur_log",)
        outputs = ("images",)

        def run(self, ctx: RunContext) -> None: ...

    class CycleB(Stage):
        id = "S08"
        name = "b"
        inputs = ("images",)
        outputs = ("blur_log",)

        def run(self, ctx: RunContext) -> None: ...

    with pytest.raises(RunError, match="duplicate stage id"):
        StageRegistry([Ingest(), Ingest()])
    with pytest.raises(RunError, match="produced by both"):
        StageRegistry([Ingest(), Rival()])
    with pytest.raises(RunError, match="must look like"):
        StageRegistry([BadId()])
    with pytest.raises(RunError, match="no contract"):
        StageRegistry([NoContract()])
    with pytest.raises(RunError, match="produced by no stage"):
        StageRegistry([UnknownInput()])
    with pytest.raises(RunError, match="unknown config section"):
        StageRegistry([BadSection()])
    with pytest.raises(RunError, match="reads its own output"):
        StageRegistry([SelfRead()])
    with pytest.raises(RunError, match="cycle"):
        StageRegistry([CycleA(), CycleB()])


def test_registry_unknown_ids() -> None:
    reg = toy_registry()
    with pytest.raises(RunError, match="unknown stage"):
        reg.get("S99")
    with pytest.raises(RunError, match="no stage produces"):
        reg.producer("findings")


# ---- the headline behaviour: running twice executes each stage once ----------------------------
def test_second_run_is_fully_cached(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    first = m.execute()
    assert first.ran == ["S01", "S02", "S03", "S04"]
    second = manager(cfg, data_dir, m.run_id).execute()
    assert second.cached == ["S01", "S02", "S03", "S04"]
    assert second.ran == []
    assert Counter({"S01": 1, "S02": 1, "S03": 1, "S04": 1}) == COUNTS


def test_manifests_are_written_and_correct(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    m.execute()
    man = m.manifest("S03")
    assert man is not None
    assert man["status"] == "ok" and man["stage_id"] == "S03"
    assert man["config_sections"] == {"forecast": cfg.section_hash("forecast")}
    assert man["inputs"].keys() == {"blur_log"}
    out = man["outputs"]["detections"]
    stage_dir = m.run_dir / "S03_detect"
    assert out["sha256"] == sha256_file(stage_dir / out["file"])
    assert out["rows"] == 2
    assert man["seconds"] >= 0
    assert {"sha", "dirty"} <= man["git"].keys()
    assert len(man["cache_key"]) == 64
    # run metadata and last execution record
    meta = json.loads((m.run_dir / "_run.json").read_text())
    assert meta["corridor_id"] == "synthetic" and meta["config_hashes"] == cfg.section_hashes()
    last = json.loads((m.run_dir / LAST_EXECUTION).read_text())
    assert last["actions"]["S01"]["action"] == "ran"
    # every stage has a manifest
    assert all((m.run_dir / s.dirname / MANIFEST).exists() for s in toy_registry())


def test_run_id_format(cfg: Config, data_dir: Path) -> None:
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", manager(cfg, data_dir).run_id)


# ---- config changes re-run only dependents ----------------------------------------------------
def test_config_change_reruns_only_dependent_stages(cfg_dir: Path, data_dir: Path) -> None:
    c1 = load_config(cfg_dir)
    m1 = manager(c1, data_dir)
    m1.execute()
    COUNTS.clear()

    _edit(cfg_dir / "forecast.yaml", lambda d: d.update({"draws": 123}))
    c2 = load_config(cfg_dir)
    report = manager(c2, data_dir, m1.run_id).execute()
    # S03 depends on forecast and its output changes, so S04 re-runs too; S01 and S02 stay cached.
    assert report.cached == ["S01", "S02"]
    assert report.ran == ["S03", "S04"]
    assert Counter({"S03": 1, "S04": 1}) == COUNTS


def test_unchanged_output_keeps_downstream_cached(cfg_dir: Path, data_dir: Path) -> None:
    c1 = load_config(cfg_dir)
    m1 = manager(c1, data_dir)
    m1.execute()
    COUNTS.clear()

    # S03 depends on the forecast section, but this value does not change what it writes.
    _edit(cfg_dir / "forecast.yaml", lambda d: d.update({"at_risk_p": 0.6}))
    report = manager(load_config(cfg_dir), data_dir, m1.run_id).execute()
    assert report.ran == ["S03"]
    assert report.cached == ["S01", "S02", "S04"]


def test_unrelated_config_section_changes_nothing(cfg_dir: Path, data_dir: Path) -> None:
    m1 = manager(load_config(cfg_dir), data_dir)
    m1.execute()
    COUNTS.clear()
    _edit(cfg_dir / "safety.yaml", lambda d: d.update({"horizon_months": 6}))
    report = manager(load_config(cfg_dir), data_dir, m1.run_id).execute()
    assert report.ran == []


def test_seed_change_reruns_everything(cfg_dir: Path, data_dir: Path) -> None:
    m1 = manager(load_config(cfg_dir), data_dir)
    m1.execute()
    _edit(cfg_dir / "pipeline.yaml", lambda d: d.update({"seed": 1}))
    report = manager(load_config(cfg_dir), data_dir, m1.run_id).execute()
    assert report.ran == ["S01", "S02", "S03", "S04"]


def test_stage_version_bump_invalidates(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    m.execute()

    class IngestV2(Ingest):
        version = "2"

    reg = StageRegistry([IngestV2(), Blur(), Detect(), Project()])
    report = RunManager(data_dir, reg, cfg, "synthetic", run_id=m.run_id).execute()
    assert "S01" in report.ran
    assert report.cached == ["S02", "S03", "S04"]  # identical output, so downstream is reused


# ---- force, from, until -----------------------------------------------------------------------
def test_force_reruns_stage_but_not_unchanged_downstream(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    m.execute()
    COUNTS.clear()
    report = manager(cfg, data_dir, m.run_id).execute(force=["S02"])
    assert report.ran == ["S02"]
    assert report.cached == ["S01", "S03", "S04"]


def test_force_all_and_unknown_force(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    m.execute()
    assert manager(cfg, data_dir, m.run_id).execute(force=["all"]).ran == [
        "S01",
        "S02",
        "S03",
        "S04",
    ]
    with pytest.raises(RunError, match="unknown stage"):
        manager(cfg, data_dir, m.run_id).execute(force=["S77"])


def test_until_and_from(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    first = m.execute(until_stage="S02")
    assert first.ran == ["S01", "S02"]
    assert first.skipped == ["S03", "S04"]
    assert COUNTS["S03"] == 0

    second = manager(cfg, data_dir, m.run_id).execute(from_stage="S03")
    assert second.ran == ["S03", "S04"]
    assert second.skipped == ["S01", "S02"]


def test_from_without_upstream_manifest_fails(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    with pytest.raises(RunError, match="has not run"):
        m.execute(from_stage="S03")


def test_tampered_output_is_recomputed(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    m.execute()
    COUNTS.clear()
    victim = m.run_dir / "S02_blur" / "blur_log.parquet"
    df = pd.read_parquet(victim)
    df["n_faces"] = 99
    df.to_parquet(victim)
    report = manager(cfg, data_dir, m.run_id).execute()
    assert "S02" in report.ran
    assert pd.read_parquet(victim)["n_faces"].tolist() != [99, 99]


# ---- failures ---------------------------------------------------------------------------------
class Flaky(Stage):
    id = "S02"
    name = "blur"
    inputs = ("images",)
    outputs = ("blur_log",)

    def run(self, ctx: RunContext) -> None:
        COUNTS[self.id] += 1
        if FLAGS["boom"]:
            ctx.write("blur_log", sample_frame("blur_log"))  # partial output before failing
            raise ValueError("kaboom")
        ctx.write("blur_log", sample_frame("blur_log"))


def test_failure_cleans_up_and_retries_only_failed_stage(cfg: Config, data_dir: Path) -> None:
    reg = StageRegistry([Ingest(), Flaky()])
    m = RunManager(data_dir, reg, cfg, "synthetic")
    FLAGS["boom"] = True
    with pytest.raises(StageError, match="kaboom"):
        m.execute()
    assert not (m.run_dir / "S02_blur").exists()
    assert m.manifest("S02") is None
    assert m.manifest("S01") is not None  # the earlier stage completed

    FLAGS["boom"] = False
    COUNTS.clear()
    report = RunManager(data_dir, reg, cfg, "synthetic", run_id=m.run_id).execute()
    assert report.cached == ["S01"] and report.ran == ["S02"]
    assert Counter({"S02": 1}) == COUNTS


def test_stage_interface_violations(cfg: Config, data_dir: Path) -> None:
    class ReadsUndeclared(Stage):
        id = "S02"
        name = "bad_read"
        inputs = ("images",)
        outputs = ("blur_log",)

        def run(self, ctx: RunContext) -> None:
            ctx.read("images_qc")

    class WritesUndeclared(Stage):
        id = "S02"
        name = "bad_write"
        outputs = ("blur_log",)

        def run(self, ctx: RunContext) -> None:
            ctx.write("detections", sample_frame("detections"))

    class MissingOutput(Stage):
        id = "S02"
        name = "missing"
        outputs = ("blur_log", "detections")

        def run(self, ctx: RunContext) -> None:
            ctx.write("blur_log", sample_frame("blur_log"))

    class InvalidFrame(Stage):
        id = "S02"
        name = "invalid"
        outputs = ("blur_log",)

        def run(self, ctx: RunContext) -> None:
            ctx.write("blur_log", sample_frame("blur_log").drop(columns=["n_faces"]))

    for stage_cls, msg in [
        (ReadsUndeclared, "undeclared input"),
        (WritesUndeclared, "undeclared output"),
        (MissingOutput, "not written"),
        (InvalidFrame, "missing columns"),
    ]:
        reg = StageRegistry([Ingest(), stage_cls()])
        m = RunManager(data_dir, reg, cfg, "synthetic")
        with pytest.raises(StageError, match=msg):
            m.execute()
        assert not (m.run_dir / f"S02_{stage_cls.name}").exists()


# ---- extras (non-tabular outputs such as blurred images) -------------------------------------
class WriteExtra(Stage):
    id = "S05"
    name = "extra_writer"
    outputs = ("blur_log",)
    extra_outputs = ("images_blurred",)

    def run(self, ctx: RunContext) -> None:
        COUNTS[self.id] += 1
        d = ctx.extra_dir("images_blurred")
        (d / "a.jpg").write_bytes(b"aaa")
        (d / "b.jpg").write_bytes(b"bbbb")
        ctx.write("blur_log", sample_frame("blur_log"))


class ReadExtra(Stage):
    id = "S06"
    name = "extra_reader"
    extra_inputs = ("images_blurred",)
    outputs = ("images_qc",)

    def run(self, ctx: RunContext) -> None:
        COUNTS[self.id] += 1
        n = len(list(ctx.extra_dir("images_blurred").glob("*.jpg")))
        qc = sample_frame("images_qc", n=n)
        ctx.write("images_qc", qc)


def test_extra_outputs_are_hashed_and_cached(cfg: Config, data_dir: Path) -> None:
    reg = StageRegistry([WriteExtra(), ReadExtra()])
    m = RunManager(data_dir, reg, cfg, "synthetic")
    assert m.execute().ran == ["S05", "S06"]
    man = m.manifest("S05")
    assert man is not None
    extra = man["outputs"]["images_blurred"]
    assert extra["files"] == 2 and extra["bytes"] == 7 and extra["kind"] == "extra"
    assert RunManager(data_dir, reg, cfg, "synthetic", run_id=m.run_id).execute().cached == [
        "S05",
        "S06",
    ]
    # deleting a produced file invalidates the producer
    (m.run_dir / "S05_extra_writer" / "images_blurred" / "a.jpg").unlink()
    report = RunManager(data_dir, reg, cfg, "synthetic", run_id=m.run_id).execute()
    assert report.ran == ["S05"]


def test_undeclared_extra_dir(cfg: Config, data_dir: Path) -> None:
    class Bad(Stage):
        id = "S05"
        name = "bad_extra"
        outputs = ("blur_log",)

        def run(self, ctx: RunContext) -> None:
            ctx.extra_dir("nope")

    m = RunManager(data_dir, StageRegistry([Bad()]), cfg, "synthetic")
    with pytest.raises(StageError, match="undeclared extra directory"):
        m.execute()


# ---- determinism ------------------------------------------------------------------------------
def test_rng_is_deterministic_per_stage_and_salt(cfg: Config, data_dir: Path) -> None:
    m = manager(cfg, data_dir)
    stage = Ingest()
    ctx1 = m._make_ctx(stage)
    ctx2 = m._make_ctx(stage)
    assert ctx1.rng().integers(0, 10**9) == ctx2.rng().integers(0, 10**9)
    assert ctx1.rng("a").integers(0, 10**9) != ctx1.rng("b").integers(0, 10**9)
    other = m._make_ctx(Blur())
    assert ctx1.rng().integers(0, 10**9) != other.rng().integers(0, 10**9)


def test_artefacts_are_deterministic_across_runs(cfg: Config, tmp_path: Path) -> None:
    a = manager(cfg, tmp_path / "a")
    a.execute()
    b = manager(cfg, tmp_path / "b")
    b.execute()
    for sid in ("S01", "S02", "S03", "S04"):
        ma, mb = a.manifest(sid), b.manifest(sid)
        assert ma is not None and mb is not None
        assert {k: v["sha256"] for k, v in ma["outputs"].items()} == {
            k: v["sha256"] for k, v in mb["outputs"].items()
        }
        assert ma["cache_key"] == mb["cache_key"]


# ---- run ids and reopening --------------------------------------------------------------------
def test_unknown_corridor_and_run(cfg: Config, data_dir: Path) -> None:
    with pytest.raises(RunError, match="unknown corridor"):
        RunManager(data_dir, toy_registry(), cfg, "atlantis")
    with pytest.raises(RunError, match="not found"):
        RunManager(data_dir, toy_registry(), cfg, "synthetic", run_id="nope")


def test_latest_run(cfg: Config, data_dir: Path) -> None:
    assert RunManager.latest_run(data_dir) is None
    m = manager(cfg, data_dir)
    assert RunManager.latest_run(data_dir) == m.run_id
    assert RunManager.latest_run(data_dir, "synthetic") == m.run_id
    assert RunManager.latest_run(data_dir, "other") is None


def test_run_belongs_to_one_corridor(cfg_dir: Path, data_dir: Path) -> None:
    other = yaml.safe_load((cfg_dir / "corridors" / "synthetic.yaml").read_text())
    other["id"] = "other"
    (cfg_dir / "corridors" / "other.yaml").write_text(yaml.safe_dump(other))
    c = load_config(cfg_dir)
    m = RunManager(data_dir, toy_registry(), c, "synthetic")
    with pytest.raises(RunError, match="belongs to corridor"):
        RunManager(data_dir, toy_registry(), c, "other", run_id=m.run_id)


# ---- perf -------------------------------------------------------------------------------------
def test_perf_report_and_format(cfg: Config, data_dir: Path) -> None:
    partial = manager(cfg, data_dir)
    partial.execute(until_stage="S03")
    rows, groups = perf_report(partial.run_dir, toy_registry(), cfg)
    by_id = {r.stage_id: r for r in rows}
    assert by_id["S01"].ran and by_id["S01"].rows == 4  # images (2) + images_qc (2)
    assert not by_id["S04"].ran
    assert next(g for g in groups if g.name == "analytics").n_ran == 0
    assert "not run" in format_perf(rows, groups)

    full = partial.execute()  # S04 now runs too (same run)
    assert full.ran == ["S04"]
    rows, groups = perf_report(partial.run_dir, toy_registry(), cfg)
    analytics = next(g for g in groups if g.name == "analytics")
    assert analytics.n_ran == 1 and analytics.within is True
    text = format_perf(rows, groups)
    assert "S04" in text and "analytics" in text


# ---- CLI --------------------------------------------------------------------------------------
@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> list[str]:
    monkeypatch.setattr("raasta.cli.build_registry", toy_registry)
    return ["--data-dir", str(data_dir)]


def test_cli_run_twice_and_perf(cli_env: list[str]) -> None:
    runner = CliRunner()
    r1 = runner.invoke(app, ["run", "--corridor", "synthetic", *cli_env])
    assert r1.exit_code == 0, r1.output
    assert "ran" in r1.stdout and "S04" in r1.stdout
    run_line = r1.stdout.splitlines()[0]
    run_id = run_line.split()[1]

    r2 = runner.invoke(app, ["run", "--corridor", "synthetic", "--run", run_id, *cli_env])
    assert r2.exit_code == 0
    assert "cached" in r2.stdout and "ran " not in r2.stdout.replace("cached", "")

    r3 = runner.invoke(
        app, ["run", "--corridor", "synthetic", "--run", "latest", "--force", "S02", *cli_env]
    )
    assert r3.exit_code == 0
    assert any("S02" in ln and "ran" in ln for ln in r3.stdout.splitlines())

    r4 = runner.invoke(app, ["run", "--corridor", "synthetic", "--from", "S03", *cli_env])
    assert r4.exit_code == 0  # reuses the latest run

    perf = runner.invoke(app, ["perf", "--corridor", "synthetic", *cli_env])
    assert perf.exit_code == 0
    assert "seconds" in perf.stdout and "analytics" in perf.stdout


def test_cli_errors(cli_env: list[str]) -> None:
    runner = CliRunner()
    bad = runner.invoke(app, ["run", "--corridor", "atlantis", *cli_env])
    assert bad.exit_code == 1
    no_prev = runner.invoke(app, ["run", "--corridor", "synthetic", "--from", "S03", *cli_env])
    assert no_prev.exit_code == 1
    no_run = runner.invoke(app, ["perf", "--corridor", "synthetic", *cli_env])
    assert no_run.exit_code == 1


def test_cli_with_no_registered_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("raasta.cli.build_registry", lambda: StageRegistry([]))
    result = CliRunner().invoke(
        app, ["run", "--corridor", "synthetic", "--data-dir", str(tmp_path / "d")]
    )
    assert result.exit_code == 0
    assert "no stages" in result.stdout
