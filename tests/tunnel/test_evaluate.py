"""Scoring lamp detections against hand-marked lamp points."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from raasta.tunnel.evaluate import Marked, evaluate, match, read_labels


def test_each_lamp_found_once_and_duplicates_are_false_alarms() -> None:
    marked = Marked([(100, 100, True), (200, 100, True)])
    boxes = [[90, 90, 110, 110, 0.9], [92, 92, 108, 108, 0.8], [190, 90, 210, 110, 0.7]]
    s = match(boxes, marked, 0.5)
    assert (s.found, s.lamps, s.alarms) == (2, 2, 1)


def test_threshold_drops_low_scores() -> None:
    marked = Marked([(100, 100, True)])
    s = match([[90, 90, 110, 110, 0.3]], marked, 0.5)
    assert (s.found, s.alarms) == (0, 0)
    assert s.recall == 0.0


def test_small_box_is_grown_a_little() -> None:
    marked = Marked([(100, 100, True)])
    # point 3 px outside a 5 px box: found; 10 px outside: a different thing
    assert match([[103, 103, 108, 108, 1.0]], marked, 0.5).found == 1
    assert match([[110, 110, 115, 115, 1.0]], marked, 0.5).found == 0


def test_unmatched_box_in_ignore_area_is_not_counted() -> None:
    marked = Marked([(100, 100, True)], ignore=[(300, 300, 400, 400)])
    s = match([[340, 340, 360, 360, 0.9], [500, 500, 510, 510, 0.9]], marked, 0.5)
    assert (s.found, s.alarms) == (0, 1)


def test_box_takes_the_nearest_of_two_lamps_inside_it() -> None:
    marked = Marked([(100, 100, True), (130, 100, False)])
    big = [[95, 90, 140, 110, 0.9]]  # centre 117.5: nearer the unlit lamp at 130
    s = match(big, marked, 0.5)
    assert (s.found, s.found_lit, s.lit) == (1, 0, 1)


def test_box_without_score_counts_as_certain() -> None:
    assert match([[90, 90, 110, 110]], Marked([(100, 100, True)]), 0.9).found == 1


def test_evaluate_picks_best_threshold_and_groups(tmp_path: Path) -> None:
    labels = {
        "a": {"lamps": [[100, 100, "lit"], [300, 100, "unlit"]], "ignore": []},
        "b": {"lamps": [[50, 50, "lit"]], "ignore": [[0, 0, 10, 10]]},
        "_excluded": {"c": "car interior"},
    }
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    marked = read_labels(tmp_path / "labels.json", score_unlit=True)
    assert set(marked) == {"a", "b"}
    assert marked["a"].lamps[1] == (300.0, 100.0, False)
    det = {"a": [[90, 90, 110, 110, 0.9], [600, 600, 610, 610, 0.2]], "b": [[40, 40, 60, 60, 0.6]]}
    r = evaluate(det, marked, {"a": "T1", "b": "T2"}, [0.1, 0.5])
    assert r["best_threshold"] == 0.5  # 0.1 keeps the false alarm at (605, 605)
    assert (r["best"].found, r["best"].lamps, r["best"].alarms) == (2, 3, 0)
    assert r["by_group"]["T1"].lamps == 2 and r["by_group"]["T2"].found == 1
    assert r["best"].precision == 1.0 and r["best"].recall == pytest.approx(2 / 3)


def test_image_with_no_detections_entry_counts_as_nothing_found() -> None:
    r = evaluate({}, {"a": Marked([(1, 1, True)])}, {}, [0.5])
    assert r["missing_detections"] == ["a"] and r["best"].found == 0


def test_unlit_marks_become_ignore_areas_by_default(tmp_path: Path) -> None:
    labels = {"a": {"lamps": [[100, 100, "lit"], [300, 100, "unlit"]], "ignore": []}}
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    marked = read_labels(tmp_path / "labels.json")["a"]
    assert marked.lamps == [(100.0, 100.0, True)]
    assert marked.ignore == [(280.0, 80.0, 320.0, 120.0)]
    s = match([[90, 90, 110, 110, 0.9], [295, 95, 305, 105, 0.9]], marked, 0.5)
    assert (s.found, s.lamps, s.alarms) == (1, 1, 0)  # the box on the unlit lamp is neither
