"""The data folder is found from inside web/ or any subfolder, and explicit settings win."""

from __future__ import annotations

from pathlib import Path

import pytest

from raasta.core.paths import data_dir, find_dir


def test_nearest_data_folder_with_weights_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "data" / "weights").mkdir(parents=True)
    web = tmp_path / "web"
    (web / "data" / "runs").mkdir(
        parents=True
    )  # a stray folder from an earlier start inside web/: has runs only
    (web / "src").mkdir()
    monkeypatch.delenv("RAASTA_DATA_DIR", raising=False)
    monkeypatch.chdir(web / "src")
    assert find_dir("data", ("weights",)) == tmp_path / "data"
    assert (
        data_dir() == tmp_path / "data"
    )  # weights are preferred over runs, so the stray web/data is skipped
    monkeypatch.chdir(tmp_path)
    assert data_dir() == tmp_path / "data"


def test_explicit_settings_win_and_unknown_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAASTA_DATA_DIR", raising=False)
    assert data_dir() == Path("data")  # nothing found: the plain relative path
    monkeypatch.setenv("RAASTA_DATA_DIR", "/somewhere/else")
    assert data_dir() == Path("/somewhere/else")
    assert data_dir(Path("given")) == Path("given")


def test_unfinished_runs_are_not_served(tmp_path: Path) -> None:
    import json

    from raasta.core.run import FINAL_STAGE_DIR, MANIFEST, RUN_META, RunManager

    def make(run_id: str, created: str, done: bool) -> None:
        d = tmp_path / "runs" / run_id
        d.mkdir(parents=True)
        (d / RUN_META).write_text(
            json.dumps({"corridor_id": "c", "run_id": run_id, "created_at": created})
        )
        if done:
            (d / FINAL_STAGE_DIR).mkdir()
            (d / FINAL_STAGE_DIR / MANIFEST).write_text("{}")

    make("old", "2026-10-01", True)
    make("new_unfinished", "2026-10-07", False)
    assert RunManager.latest_run(tmp_path, "c") == "new_unfinished"  # resuming still sees it
    assert RunManager.latest_run(tmp_path, "c", finished=True) == "old"
    assert RunManager.latest_run(tmp_path, "other", finished=True) is None
