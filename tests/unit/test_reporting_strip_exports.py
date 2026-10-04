"""Strip chart and CSV exports on the synthetic corridor (task E4)."""

from __future__ import annotations

import csv
import io
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from raasta.api.app import create_app
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.db.repo import INTERNAL_KEYS, FileRepo
from raasta.reporting.exports import (
    SEGMENT_COLUMNS,
    WORK_ORDER_COLUMNS,
    findings_csv,
    segments_csv,
    work_orders_csv,
)
from raasta.reporting.strip import render_strip
from raasta.stages import build_registry

C = "synthetic"
NS = "{http://www.w3.org/2000/svg}"
GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "strip_synthetic_0_2200.svg"


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def data_dir(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("data")
    RunManager(d, build_registry(), cfg, C).execute()
    return d


@pytest.fixture(scope="module")
def repo(data_dir: Path, cfg: Config) -> FileRepo:
    return FileRepo.latest(data_dir, cfg, C)


def test_strip_structure(repo: FileRepo) -> None:
    svg = render_strip(repo, 0, 2200)
    root = ET.fromstring(svg)
    assert root.tag == f"{NS}svg" and root.get("data-corridor") == C
    seg_cells = [
        e
        for e in root.iter()
        if e.get("data-segment-id") and e.tag == f"{NS}rect" and e.get("height") == "30"
    ]
    assert sorted({e.get("data-segment-id") for e in seg_cells}) == sorted(
        repo.segment_table()["segment_id"]
    )
    blind = [e for e in seg_cells if e.get("data-segment-id") == "seg_01100"]
    assert (
        blind and blind[0].get("fill") == "url(#hatch)"
    )  # not assessable: pattern, not just colour
    texts = "".join(e.text or "" for e in root.iter(f"{NS}text"))
    assert "Sheet km 0 to 1" in texts and "Sheet km 2 to 2.2" in texts  # three 1 km sheets
    finding_ids = {e.get("data-finding-id") for e in root.iter() if e.get("data-finding-id")}
    shown = repo.findings_table()
    assert finding_ids == set(shown[shown["finding_type"] != "present_ok"]["finding_id"])
    assert not any(e.get("data-iv-ids") for e in root.iter())  # no plan asked for


def test_strip_with_a_plan_marks_selected_and_deferred(repo: FileRepo) -> None:
    plan = repo.plans()[1]
    root = ET.fromstring(render_strip(repo, 0, 2200, plan))
    marks = [e for e in root.iter() if e.get("data-iv-ids")]
    shown = {i for e in marks for i in e.get("data-iv-ids", "").split()}
    chosen = {i for e in marks for i in (e.get("data-selected-iv-ids") or "").split()}
    assert chosen == set(plan["selected_iv_ids"])
    deferred = shown - chosen
    assert deferred and deferred <= {
        d["iv_id"] for d in plan["deferred"]
    }  # deferred works are shown too


def test_strip_is_reproducible_and_matches_the_golden_file(repo: FileRepo) -> None:
    svg = render_strip(repo, 0, 2200)
    assert svg == render_strip(repo, 0, 2200)
    if os.environ.get("RAASTA_UPDATE_GOLDEN") or not GOLDEN.exists():
        GOLDEN.write_text(svg, encoding="utf-8")
        pytest.skip("golden strip written; rerun to compare")
    assert svg == GOLDEN.read_text(encoding="utf-8"), (
        "strip changed; if intended, rerun with RAASTA_UPDATE_GOLDEN=1"
    )


def test_strip_rejects_an_empty_range(repo: FileRepo) -> None:
    with pytest.raises(ValueError):
        render_strip(repo, 1500, 1500)


def rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def test_csv_exports(repo: FileRepo) -> None:
    f = rows(findings_csv(repo))
    assert len(f) == len(repo.findings_table()) and not set(f[0]) & INTERNAL_KEYS
    s = rows(segments_csv(repo))
    assert list(s[0]) == SEGMENT_COLUMNS and len(s) == 22
    plan = repo.plans()[1]
    reviews = [
        {
            "actor": "A. Engineer",
            "payload": {
                "item_type": "plan_item",
                "item_id": plan["selected_iv_ids"][0],
                "decision": "accept",
            },
        }
    ]
    wo = rows(work_orders_csv(repo, plan, reviews))
    assert list(wo[0]) == WORK_ORDER_COLUMNS and len(wo) == len(plan["selected_iv_ids"])
    assert [r["priority_rank"] for r in wo] == [str(k) for k in range(1, len(wo) + 1)]
    accepted = [r for r in wo if r["review_decision"] == "accept"]
    assert len(accepted) == 1 and accepted[0]["reviewer"] == "A. Engineer"
    assert all(r["treatment_description"] for r in wo)


def test_api_strip_and_exports(data_dir: Path, cfg: Config) -> None:
    c = TestClient(create_app(data_dir, cfg, [C]))
    r = c.get(f"/corridors/{C}/strip", params={"from_m": 0, "to_m": 1000})
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")
    plan_id = c.get(f"/corridors/{C}/plans").json()[0]["plan_id"]
    assert c.get(f"/corridors/{C}/strip", params={"plan_id": plan_id}).status_code == 200
    assert (
        c.get(f"/corridors/{C}/strip", params={"from_m": 0, "to_m": 9000}).status_code == 422
    )  # too long a request
    assert (
        c.get(f"/corridors/{C}/strip", params={"from_m": 3000, "to_m": 4000}).status_code == 422
    )  # beyond the road
    assert c.get(f"/corridors/{C}/strip", params={"plan_id": "nope"}).status_code == 404
    for path in ("export/findings.csv", "export/segments.csv", f"plans/{plan_id}/work_orders.csv"):
        resp = c.get(f"/corridors/{C}/{path}")
        assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/csv")
        assert "attachment" in resp.headers["content-disposition"]
