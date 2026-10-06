"""The field audit tools: Wilson interval, per-class precision, frame-level recall, sampling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from raasta.eval.audit import frame_summary, pick, summarise, wilson, write_summary


def test_wilson_interval() -> None:
    lo, hi = wilson(12, 16)
    assert 0.5 < lo < 0.75 < hi < 0.92
    assert wilson(0, 0)[0] != wilson(0, 0)[0]  # nan
    assert wilson(10, 10)[1] == 1.0 and wilson(0, 10)[0] == 0.0


def test_pick_is_stratified_and_reproducible() -> None:
    d = pd.DataFrame({"class_name": ["a"] * 30 + ["b"] * 3, "det_id": range(33)})
    p1, p2 = pick(d, 16, 0), pick(d, 16, 0)
    assert p1["det_id"].tolist() == p2["det_id"].tolist()
    assert (p1["class_name"] == "a").sum() == 16 and (p1["class_name"] == "b").sum() == 3


def _csv(tmp_path: Path, verdicts: list[str], cls: str = "pothole") -> Path:
    path = tmp_path / "a.csv"
    pd.DataFrame({"class_name": [cls] * len(verdicts), "verdict": verdicts}).to_csv(
        path, index=False
    )
    return path


def test_summarise_counts_and_refuses_blanks(tmp_path: Path) -> None:
    s = summarise(
        _csv(tmp_path, ["tp"] * 6 + ["fp"] * 2 + ["unsure"]), corridor="c", run_id="r", reviewer="x"
    )
    v = s["per_class"]["pothole"]
    assert (v["tp"], v["fp"], v["unsure"]) == (6, 2, 1) and v["precision"] == 0.75
    with pytest.raises(ValueError, match="no verdict"):
        summarise(_csv(tmp_path, ["tp", ""]), corridor="c", run_id="r", reviewer="x")
    with pytest.raises(ValueError, match="unknown verdicts"):
        summarise(_csv(tmp_path, ["yes"]), corridor="c", run_id="r", reviewer="x")
    write_summary(s, tmp_path)
    assert (tmp_path / "field_audit.json").exists()


def test_frame_recall(tmp_path: Path) -> None:
    path = _csv(tmp_path, ["ok", "ok", "partial", "missed", "clean", "fp_only"])
    s = frame_summary(path, corridor="c", run_id="r", reviewer="x")
    assert s["frames_with_visible_distress"] == 4
    assert s["found_some"]["share"] == 0.75 and s["found_all"]["share"] == 0.5
    none = frame_summary(_csv(tmp_path, ["clean", "clean"]), corridor="c", run_id="r", reviewer="x")
    assert none["found_some"]["share"] is None
