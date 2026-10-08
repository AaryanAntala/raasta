"""The API on the synthetic corridor (tasks E1-E3): every endpoint, no internal keys, plans, reviews, audit chain."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from raasta.api.app import create_app, public
from raasta.api.audit import GENESIS, AuditLog, SessionStore
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.db.repo import INTERNAL_KEYS, FileRepo, NotFoundError
from raasta.optimise.mckp import solve
from raasta.stages import build_registry

C = "synthetic"


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def data_dir(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("data")
    RunManager(d, build_registry(), cfg, C).execute()
    return d


@pytest.fixture
def client(data_dir: Path, cfg: Config, tmp_path: Path) -> TestClient:
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "model_a_public.json").write_text(
        '{"model": "A", "note": "n", "runs": {"r": {"licence_tier": "poc", "test": {"overall": {"ap50": 0.4}}, "val": {}}}}'
    )
    return TestClient(create_app(data_dir, cfg, [C], metrics_dir=tmp_path / "m"))


def keys_anywhere(v: Any) -> set[str]:
    if isinstance(v, dict):
        return set(v) | set().union(*(keys_anywhere(x) for x in v.values())) if v else set()
    if isinstance(v, list):
        return set().union(*(keys_anywhere(x) for x in v)) if v else set()
    return set()


# ------------------------------------------------------------------ read endpoints
def test_health_and_corridors(client: TestClient) -> None:
    assert client.get("/health").json()["corridors"] == [C]
    (c,) = client.get("/corridors").json()
    assert c["id"] == C and "geometry" not in c and c["length_km"] == pytest.approx(2.2, abs=0.01)
    detail = client.get(f"/corridors/{C}").json()
    assert detail["geometry"]["type"] == "LineString" and detail["segments"]["total"] == 22
    # the synthetic corridor's frames are not Mapillary's, so only OpenStreetMap is credited (Mapillary runs credit both)
    assert not any("Mapillary" in a for a in detail["attribution"])
    assert any("OpenStreetMap" in a for a in detail["attribution"])
    assert client.get("/corridors/nope").status_code == 404


def test_segments_and_segment_detail(client: TestClient) -> None:
    fc = client.get(f"/corridors/{C}/segments").json()
    assert fc["type"] == "FeatureCollection" and len(fc["features"]) == 22
    props = {f["properties"]["segment_id"]: f["properties"] for f in fc["features"]}
    assert (
        props["seg_01100"]["assessable"] is False and props["seg_01100"]["band"] is None
    )  # not assessable: no rating
    s = client.get(f"/corridors/{C}/segments/seg_00500").json()
    assert (
        s["rating"]["band"] in ("Good", "Fair", "Poor")
        and len(s["forecast"]) >= 3
        and set(s["drainage"]) == {"L", "R"}
    )
    assert client.get(f"/corridors/{C}/segments/seg_99999").status_code == 404


def test_findings_and_finding_detail(client: TestClient) -> None:
    allf = client.get(f"/corridors/{C}/findings").json()
    missing = client.get(f"/corridors/{C}/findings", params={"type": "missing"}).json()
    assert 0 < len(missing) < len(allf) and all(f["finding_type"] == "missing" for f in missing)
    assert all(-180 <= f["lon"] <= 180 and f["segment_id"] for f in allf)
    one = client.get(f"/corridors/{C}/findings/{missing[0]['finding_id']}").json()
    assert one["requirement"]["rule_id"] == one["rule_id"] and one["citation"]
    assert client.get(f"/corridors/{C}/findings/fnd_99999").status_code == 404


def test_at_risk_frontier_plans_monsoon_resurvey(client: TestClient) -> None:
    risk = client.get(f"/corridors/{C}/at-risk").json()
    p = [r["p_below_2_12m"] for r in risk]
    assert p == sorted(p, reverse=True)
    for sc in ("standard", "pre_monsoon"):
        assert len(client.get(f"/corridors/{C}/frontier", params={"scenario": sc}).json()) == 25
    assert client.get(f"/corridors/{C}/frontier", params={"scenario": "bogus"}).status_code == 422
    plans = client.get(f"/corridors/{C}/plans").json()
    assert len(plans) == 8 and all("outcome" in pl["params"] for pl in plans)
    one = client.get(f"/corridors/{C}/plans/{plans[0]['plan_id']}").json()
    assert one["plan_id"] == plans[0]["plan_id"]
    m = client.get(f"/corridors/{C}/monsoon").json()
    assert m["timing"]["months_to_onset"] == 8 and "assessed_km" in m["summary"]
    rs = client.get(f"/corridors/{C}/resurvey").json()
    assert len(rs) == 4 and all(r["segment_id"] for r in rs)
    ev = client.get("/eval/summary").json()
    assert ev["models"]["A"]["runs"]["r"]["test"]["overall"]["ap50"] == 0.4


def test_sections_scorecard_adds_up_and_ranks_worst_first(client: TestClient) -> None:
    rows = client.get(f"/corridors/{C}/sections", params={"block_km": 1}).json()
    corridor = client.get(f"/corridors/{C}").json()
    assert sum(r["stretches"] for r in rows) == corridor["segments"]["total"]
    findings = client.get(f"/corridors/{C}/findings").json()
    shown = [
        f
        for f in findings
        if f["finding_type"] in ("missing", "damaged", "faded", "obscured", "distress")
    ]
    assert sum(
        r[f"{k}_{lv}"]
        for r in rows
        for k in ("surface", "assets")
        for lv in ("critical", "major", "advisory")
    ) == len(shown)
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    crit = [r["surface_critical"] + r["assets_critical"] for r in rows]
    assert crit == sorted(crit, reverse=True)
    assert client.get(f"/corridors/{C}/export/sections.csv").text.startswith("ch_start_m")


def test_no_response_carries_internal_keys(client: TestClient) -> None:
    fc = client.get(f"/corridors/{C}/segments").json()
    findings = client.get(f"/corridors/{C}/findings").json()
    plans = client.get(f"/corridors/{C}/plans").json()
    urls = [
        "/health", "/corridors", f"/corridors/{C}", f"/corridors/{C}/segments", f"/corridors/{C}/at-risk",
        f"/corridors/{C}/frontier", f"/corridors/{C}/plans", f"/corridors/{C}/monsoon", f"/corridors/{C}/resurvey",
        "/eval/summary",
        *(f"/corridors/{C}/segments/{f['properties']['segment_id']}" for f in fc["features"]),
        *(f"/corridors/{C}/findings/{f['finding_id']}" for f in findings),
        *(f"/corridors/{C}/plans/{p['plan_id']}" for p in plans),
    ]  # fmt: skip
    for u in urls:
        r = client.get(u)
        assert r.status_code == 200, u
        assert not keys_anywhere(r.json()) & INTERNAL_KEYS, u
    posted = client.post(f"/corridors/{C}/plan", json={"budget_inr": 50000}).json()
    assert not keys_anywhere(posted) & INTERNAL_KEYS


def test_public_filter_is_recursive() -> None:
    assert public(
        {
            "a": 1,
            "status": 2,
            "b": [{"rule_status": 3, "c": {"licence_tier": 4, "source": 5, "d": 6}}],
        }
    ) == {"a": 1, "b": [{"c": {"d": 6}}]}


def test_latency_on_the_fixture(client: TestClient) -> None:
    times = []
    for u in [
        f"/corridors/{C}/segments",
        f"/corridors/{C}/findings",
        f"/corridors/{C}/at-risk",
        f"/corridors/{C}/frontier",
    ] * 10:
        t0 = time.perf_counter()
        client.get(u)
        times.append(time.perf_counter() - t0)
    assert np.percentile(times, 95) < 0.15


# ------------------------------------------------------------------ live plan
def test_plan_matches_the_solver_and_validates(
    client: TestClient, data_dir: Path, cfg: Config
) -> None:
    repo = FileRepo.latest(data_dir, cfg, C)
    items = repo.interventions("standard")
    expect = solve(
        items,
        50000,
        lam=1.0,
        min_benefit_cost_ratio=cfg.pipeline.planning.min_benefit_cost_ratio,
        segment_lengths=repo.segment_lengths(),
    )
    got = client.post(f"/corridors/{C}/plan", json={"budget_inr": 50000}).json()
    assert got["selected_iv_ids"] == expect.selected and got["params"]["outcome"] == expect.status
    assert got["totals"]["cost_inr"] == expect.totals["cost_inr"] and "status" not in got["params"]
    tight = client.post(
        f"/corridors/{C}/plan", json={"budget_inr": 0, "scenario": "pre_monsoon"}
    ).json()
    assert (
        tight["params"]["outcome"] == "must_do_exceeds_budget"
        and tight["params"]["shortfall_inr"] > 0
    )
    for bad in (
        {"budget_inr": -1},
        {"budget_inr": 10**12},
        {"budget_inr": 10, "extra": 1},
        {"budget_inr": 10, "scenario": "x"},
        {"budget_inr": 10, "lambda_safety": -1},
    ):
        assert client.post(f"/corridors/{C}/plan", json=bad).status_code == 422, bad


def test_plan_is_rate_limited(data_dir: Path, cfg: Config) -> None:
    c = TestClient(create_app(data_dir, cfg, [C]))
    codes = [
        c.post(f"/corridors/{C}/plan", json={"budget_inr": 1000}).status_code for _ in range(31)
    ]
    assert codes[:30] == [200] * 30 and codes[30] == 429


# ------------------------------------------------------------------ reviews and audit
def test_reviews_chain_isolation_reset_and_read_only(data_dir: Path, cfg: Config) -> None:
    app = create_app(data_dir, cfg, [C])
    a, b = TestClient(app), TestClient(app)
    fid = a.get(f"/corridors/{C}/findings").json()[0]["finding_id"]
    before = a.get(f"/corridors/{C}/findings").json()
    r1 = a.post(
        f"/corridors/{C}/reviews",
        json={
            "item_type": "finding",
            "item_id": fid,
            "decision": "accept",
            "reviewer_name": "A. Engineer",
        },
    )
    assert (
        r1.status_code == 200
        and r1.json()["prev_hash"] == GENESIS
        and r1.json()["actor"] == "A. Engineer"
    )
    iv = a.get(f"/corridors/{C}/plans").json()[0]["selected_iv_ids"][0]
    r2 = a.post(
        f"/corridors/{C}/reviews",
        json={
            "item_type": "plan_item",
            "item_id": iv,
            "decision": "reject",
            "reviewer_name": "A. Engineer",
            "note": "already repaired",
        },
    )
    assert r2.json()["prev_hash"] == r1.json()["hash"]
    log = a.get("/audit-log", params={"verify": True}).json()
    assert len(log["entries"]) == 2 and log["verification"] == {
        "valid": True,
        "first_bad_seq": None,
        "n": 2,
    }
    assert b.get("/audit-log").json()["entries"] == []  # another browser session sees nothing
    assert a.get(f"/corridors/{C}/findings").json() == before  # reviews never change the results
    assert (
        a.post(
            f"/corridors/{C}/reviews",
            json={
                "item_type": "finding",
                "item_id": "fnd_99999",
                "decision": "accept",
                "reviewer_name": "x",
            },
        ).status_code
        == 404
    )
    assert (
        a.post(
            f"/corridors/{C}/reviews",
            json={
                "item_type": "finding",
                "item_id": fid,
                "decision": "approve",
                "reviewer_name": "x",
            },
        ).status_code
        == 422
    )
    assert (
        a.post(
            f"/corridors/{C}/reviews",
            json={
                "item_type": "finding",
                "item_id": fid,
                "decision": "accept",
                "reviewer_name": "",
            },
        ).status_code
        == 422
    )
    a.post("/reset-demo")
    assert a.get("/audit-log").json()["entries"] == []


def test_signoff_needs_every_critical_finding_decided(data_dir: Path, cfg: Config) -> None:
    c = TestClient(create_app(data_dir, cfg, [C]))
    body = {
        "budget_inr": 5_000_000,
        "engineer_name": "A. Engineer",
        "designation": "EE, Road Division",
    }
    critical = [
        f["finding_id"]
        for f in c.get(f"/corridors/{C}/findings", params={"criticality": "critical"}).json()
        if f["finding_type"] in ("missing", "damaged", "faded", "obscured")
    ]
    assert critical, "the fixture has critical findings"
    r = c.post(f"/corridors/{C}/signoff", json=body)
    assert r.status_code == 409 and str(len(critical)) in r.json()["detail"]
    for fid in critical:
        rv = {
            "item_type": "finding",
            "item_id": fid,
            "decision": "accept",
            "reviewer_name": "A. Engineer",
        }
        assert c.post(f"/corridors/{C}/reviews", json=rv).status_code == 200
    r = c.post(f"/corridors/{C}/signoff", json=body)
    assert r.status_code == 200, r.text
    entry, plan = r.json()["entry"], r.json()["plan"]
    assert entry["action"] == "plan.signoff" and len(entry["payload"]["plan_sha256"]) == 64
    assert entry["payload"]["selected_iv_ids"] == plan["selected_iv_ids"]
    assert c.get("/audit-log", params={"verify": True}).json()["verification"]["valid"]


def test_audit_chain_detects_tampering() -> None:
    log = AuditLog()
    for k in range(4):
        log.append("me", "review.accept", {"item": k})
    assert log.verify()["valid"]
    log.entries[1]["payload"]["item"] = 99  # edit an entry
    assert log.verify() == {"valid": False, "first_bad_seq": 2, "n": 4}
    log2 = AuditLog()
    for k in range(3):
        log2.append("me", "a", {"k": k})
    del log2.entries[1]  # remove an entry
    assert log2.verify()["first_bad_seq"] == 2
    full = AuditLog(max_entries=1)
    full.append("me", "a", {})
    with pytest.raises(OverflowError):
        full.append("me", "a", {})


def test_session_store_is_bounded() -> None:
    s = SessionStore(max_sessions=2)
    s.get("a").append("x", "a", {})
    s.get("b")
    s.get("c")  # evicts the oldest
    assert s.get("a").entries == []


# ------------------------------------------------------------------ images
def test_only_blurred_images_are_served(data_dir: Path, cfg: Config, tmp_path: Path) -> None:
    repo = FileRepo.latest(data_dir, cfg, C)
    blur_dir = repo.run_dir / "S02_blur" / "images_blurred"
    blur_dir.mkdir(parents=True, exist_ok=True)
    (blur_dir / "ok.jpg").write_bytes(b"\xff\xd8blurred")
    (tmp_path / "raw.jpg").write_bytes(b"\xff\xd8raw")
    repo._blur = pd.DataFrame(  # type: ignore[misc]
        {
            "image_id": ["ok", "raw", "rel", "escape"],
            "blurred_path": [
                str(blur_dir / "ok.jpg"),
                str(tmp_path / "raw.jpg"),
                "S02_blur/images_blurred/ok.jpg",
                "S02_blur/images_blurred/../../x.jpg",
            ],
        }
    ).set_index("image_id", drop=False)
    assert repo.image_path("ok") == (blur_dir / "ok.jpg").resolve()
    assert (
        repo.image_path("rel") == (blur_dir / "ok.jpg").resolve()
    )  # relative to the run folder (a packed copy)
    with pytest.raises(NotFoundError):
        repo.image_path("escape")  # ".." cannot leave the blurred folder
    with pytest.raises(NotFoundError):
        repo.image_path("raw")  # a path outside the blurred folder is refused
    with pytest.raises(NotFoundError):
        repo.image_path("fx_00000")  # the fixture has no image files
    app = create_app(data_dir, cfg, [C])
    assert TestClient(app).get(f"/corridors/{C}/images/fx_00000").status_code == 404


def test_image_detections_only_for_served_frames(data_dir: Path, cfg: Config) -> None:
    repo = FileRepo.latest(data_dir, cfg, C)
    served = repo._blur.index[0]
    doc = repo.image_detections(served)
    assert doc["width"] == 1920 and all(
        {"x1", "y2", "class_name", "sign_type"} <= set(b) for b in doc["boxes"]
    )
    scores = [b["score"] for b in doc["boxes"]]
    assert scores == sorted(scores, reverse=True)
    with pytest.raises(NotFoundError):
        repo.image_detections("not_a_frame")
    c = TestClient(create_app(data_dir, cfg, [C]))
    assert c.get(f"/corridors/{C}/images/{served}/detections").status_code == 200
    assert c.get(f"/corridors/{C}/images/nope/detections").status_code == 404


def test_works_and_sensitivity(client: TestClient) -> None:
    for sc in ("standard", "pre_monsoon"):
        works = client.get(f"/corridors/{C}/works", params={"scenario": sc}).json()
        assert works and all(
            w["ch_from_m"] <= w["ch_to_m"] and w["treatment_description"] for w in works
        )
        assert not keys_anywhere(works) & INTERNAL_KEYS
        sens = client.get(f"/corridors/{C}/sensitivity", params={"scenario": sc}).json()
        assert len(sens) == 6 and all(0 <= s["jaccard"] <= 1 for s in sens)
    std = {w["iv_id"] for w in client.get(f"/corridors/{C}/works").json()}
    plan = client.get(f"/corridors/{C}/plans").json()[0]
    assert set(plan["selected_iv_ids"]) <= std  # every selected work can be looked up


def test_static_app_is_served_with_a_fresh_page(
    data_dir: Path, cfg: Config, tmp_path: Path
) -> None:
    web = tmp_path / "dist"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<html>raasta</html>")
    (web / "assets" / "app-abc.js").write_text("x")
    c = TestClient(create_app(data_dir, cfg, [C], static_dir=web))
    page = c.get("/")
    assert (
        page.status_code == 200
        and "raasta" in page.text
        and page.headers["cache-control"] == "no-cache"
    )
    assert c.get("/assets/app-abc.js").status_code == 200
    assert c.get("/health").json()["ok"] is True  # API routes still win over the static mount


def test_committed_openapi_schema_is_current(cfg: Config, tmp_path: Path) -> None:
    import json

    committed = json.loads(
        (Path(__file__).resolve().parents[2] / "docs" / "openapi.json").read_text()
    )
    assert create_app(tmp_path, cfg, []).openapi() == committed, "run: raasta api openapi"


def test_changes_endpoint_compares_a_survey_with_itself(client: TestClient) -> None:
    out = client.get(f"/corridors/{C}/changes", params={"against": C}).json()
    s = out["summary"]
    assert s["segments_compared"] > 0 and s["band_changes"] == 0
    assert set(out["assets"]["counts"]) == {"persisting", "new", "not_seen_again", "not_resurveyed"}
    assert out["assets"]["counts"]["new"] == 0 and out["assets"]["counts"]["not_seen_again"] == 0
    assert client.get(f"/corridors/{C}/changes", params={"against": "nope"}).status_code == 404


def test_uploads_are_on_by_default_everywhere() -> None:
    from raasta.api.app import uploads_allowed

    assert uploads_allowed({}) is True
    assert uploads_allowed({"RAASTA_ENV": "hosted"}) is True
    assert uploads_allowed({"RAASTA_ALLOW_UPLOADS": "0"}) is False


def test_register_lists_every_detection_and_exports(client: TestClient) -> None:
    rows = client.get(f"/corridors/{C}/register").json()
    assert rows and {"obs_id", "class_name", "chainage_m", "lon", "lat", "image_id", "kind"} <= set(
        rows[0]
    )
    assert [r["chainage_m"] for r in rows] == sorted(r["chainage_m"] for r in rows)
    kinds = {r["kind"] for r in rows}
    assert kinds <= {"distress", "asset"}
    only = client.get(f"/corridors/{C}/register", params={"kind": "asset"}).json()
    assert only and all(r["kind"] == "asset" for r in only)
    assert client.get(f"/corridors/{C}/register", params={"kind": "bad"}).status_code == 422
    csv = client.get(f"/corridors/{C}/export/register.csv")
    assert csv.status_code == 200 and csv.text.splitlines()[0].startswith("obs_id,kind,class_name")
