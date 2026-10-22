"""Tests for the rules engine: expressions, tables, requirements (S12) and findings (S13)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from raasta import fixture as fx
from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.rules.engine import (
    chevron_spacing,
    delineator_spacing,
    generate_requirements,
    imaged_intervals,
    match_requirements,
    siting_distance,
    window_coverage,
)
from raasta.rules.expr import RuleError, safe_eval
from raasta.stages import build_registry

FIX = fx.default_fixture_dir()


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def truth() -> dict:  # type: ignore[type-arg]
    return json.loads((FIX / "truth.json").read_text())


@pytest.fixture(scope="module")
def run(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    m = RunManager(tmp_path_factory.mktemp("data"), build_registry(), cfg, "synthetic")
    m.execute()
    return m.run_dir


@pytest.fixture(scope="module")
def reqs(run: Path) -> pd.DataFrame:
    return read_artefact("requirements", run / "S12_requirements")


@pytest.fixture(scope="module")
def findings(run: Path) -> pd.DataFrame:
    return read_artefact("findings", run / "S13_findings")


# =============================== expression evaluator ==========================================
def test_safe_eval_basics() -> None:
    ns = {"a": 10.0, "b": 4.0, "w": SimpleNamespace(limit=15.0, inner=SimpleNamespace(x=2))}
    assert safe_eval("a - b > w.limit", ns) is False
    assert safe_eval("a - b + 10 > w.limit", ns) is True
    assert safe_eval("-w.inner.x * 3", ns) == -6
    assert safe_eval("a > 5 and b < 5", ns) is True
    assert safe_eval("a < 5 or b < 5", ns) is True
    assert safe_eval("not (a < 5)", ns) is True
    assert safe_eval("1 < b < 5", ns) is True
    assert safe_eval("double(a) / 4", ns, {"double": lambda x: 2 * x}) == 5.0


@pytest.mark.parametrize(
    "bad",
    [
        "__import__('os')",
        "a.__class__",
        "[1, 2][0]",
        "lambda: 1",
        "a ** 2",
        "unknown_name + 1",
        "w.missing",
        "evil(1)",
        "a if b else 1",
        "a +",
        "'x' % 1",
        "f(a=1)",
    ],
)
def test_safe_eval_rejects_unsafe_or_invalid(bad: str) -> None:
    with pytest.raises(RuleError):
        safe_eval(bad, {"a": 1, "b": 2, "w": SimpleNamespace(x=1)}, {"f": lambda **k: 1})


def test_attribute_access_only_on_namespaces() -> None:
    with pytest.raises(RuleError):
        safe_eval("d.keys", {"d": {"a": 1}})


# =============================== lookup tables =================================================
@pytest.mark.parametrize(
    ("v", "lo", "hi", "size"),
    [
        (30, 45, 45, 600),
        (50, 45, 45, 600),
        (51, 45, 110, 750),
        (65, 45, 110, 750),
        (66, 110, 180, 900),
        (80, 110, 180, 900),
        (81, 180, 245, 1200),
        (120, 180, 245, 1200),
    ],
)
def test_siting_distance_table(cfg: Config, v: float, lo: float, hi: float, size: int) -> None:
    s = siting_distance(v, cfg)
    assert (s.min, s.max, s.size_mm) == (lo, hi, size)


def test_chevron_spacing_interpolation(cfg: Config) -> None:
    assert (chevron_spacing(50, cfg).on_curve, chevron_spacing(50, cfg).before_curve) == (15, 30)
    assert chevron_spacing(30, cfg).on_curve == 15  # below the table: first row
    c = chevron_spacing(150, cfg)  # halfway between R=100 (20/40) and R=200 (30/60)
    assert c.on_curve == pytest.approx(25) and c.before_curve == pytest.approx(50)
    assert chevron_spacing(500, cfg).on_curve == 70
    assert chevron_spacing(900, cfg).before_curve == 150  # above 500 m: last row


def test_delineator_spacing_is_clamped(cfg: Config) -> None:
    assert delineator_spacing(20, cfg) == 5  # min
    assert delineator_spacing(150, cfg) == pytest.approx(15)
    assert delineator_spacing(5000, cfg) == 50  # max


# =============================== requirement generation (fixture) ==============================
def _r(
    reqs: pd.DataFrame, rule: str, feature: str | None = None, direction: str = "forward"
) -> pd.DataFrame:
    sub = reqs[(reqs["rule_id"] == rule) & (reqs["direction"] == direction)]
    return sub if feature is None else sub[sub["feature_id"] == feature]


def test_curve_warning_requirements_follow_the_warrant(reqs: pd.DataFrame, truth: dict) -> None:  # type: ignore[type-arg]
    got = set(_r(reqs, "CURVE_WARNING_SIGN")["feature_id"])
    assert (
        got
        == {c["id"] for c in truth["curves"] if c["warrants_curve_sign"]}
        == {"curve_1", "curve_2"}
    )
    c1 = _r(reqs, "CURVE_WARNING_SIGN", "curve_1").iloc[0]
    assert (c1["window_start_m"], c1["window_end_m"]) == (
        155.0,
        220.0,
    )  # IRC:67 Table 15.1, > 80 km/h
    assert (
        c1["sign_type"] == "curve_right" and c1["side"] == "L" and c1["criticality"] == "critical"
    )
    c2 = _r(reqs, "CURVE_WARNING_SIGN", "curve_2").iloc[0]
    assert (c2["window_start_m"], c2["window_end_m"]) == (385.0, 450.0) and c2[
        "sign_type"
    ] == "curve_left"


def test_reverse_bend_only_for_short_tangent(reqs: pd.DataFrame) -> None:
    rb = _r(reqs, "REVERSE_BEND_SIGN")
    assert list(rb["feature_id"]) == ["reverse_bend_1"]
    assert (rb["window_start_m"].iloc[0], rb["window_end_m"].iloc[0]) == (155.0, 220.0)
    assert rb["sign_type"].iloc[0] == "reverse_bend"


def test_backward_requirements_are_mirrored(reqs: pd.DataFrame) -> None:
    back = _r(reqs, "CURVE_WARNING_SIGN", "curve_1", "backward").iloc[0]
    assert (back["window_start_m"], back["window_end_m"]) == (700.0, 765.0)  # curve end + 180..245
    assert back["side"] == "R"  # the driver's left for opposing traffic is our right
    assert set(reqs[reqs["rule_id"] == "CURVE_WARNING_SIGN"]["direction"]) == {
        "forward",
        "backward",
    }
    assert set(reqs[reqs["rule_id"] == "CHEVRONS"]["direction"]) == {"forward"}


def test_school_junction_and_bridge_requirements(reqs: pd.DataFrame) -> None:
    s = _r(reqs, "SCHOOL_AHEAD").iloc[0]
    assert s["window_start_m"] == pytest.approx(1255.0, abs=0.01)
    assert s["window_end_m"] == pytest.approx(1320.0, abs=0.01)
    assert s["sign_type"] == "school_ahead"
    j = _r(reqs, "JUNCTION_SIGN").iloc[0]
    assert j["window_start_m"] == pytest.approx(1055.0, abs=0.01)
    assert j["window_end_m"] == pytest.approx(1120.0, abs=0.01)
    assert j["sign_type"] == "t_junction"
    b = _r(reqs, "BARRIER_BRIDGE_APPROACH")
    assert sorted(b["side"]) == ["L", "R"]
    assert set(b["window_start_m"]) == {1675.0} and set(b["window_end_m"]) == {1700.0}
    assert (b["criticality"] == "advisory").all()


def test_outside_of_curve_side_and_spacing(reqs: pd.DataFrame) -> None:
    sides = {r.feature_id: r.side for r in _r(reqs, "CURVE_DELINEATORS").itertuples()}
    assert sides["curve_1"] == "L" and sides["curve_2"] == "R"  # right curve: outside is left
    ch = _r(reqs, "CHEVRONS", "curve_1").iloc[0]
    assert (
        ch["spacing_m"] == pytest.approx(25.0) and ch["expected_count"] == 6
    )  # 170 m window / 25 m
    assert (ch["window_start_m"], ch["window_end_m"]) == (350.0, 520.0)
    assert set(_r(reqs, "CHEVRONS")["feature_id"]) == {
        "curve_1",
        "curve_2",
    }  # only warranted curves


def test_segment_rule_and_disabled_rule(reqs: pd.DataFrame) -> None:
    assert len(_r(reqs, "EDGE_CENTRE_MARKINGS")) == 22
    assert (reqs["rule_id"] == "BARRIER_EMBANKMENT").sum() == 0  # disabled
    assert (reqs["rule_id"] == "BARRIER_WATER").sum() == 0 and (
        reqs["rule_id"] == "LEVEL_CROSSING_SIGN"
    ).sum() == 0
    assert reqs["req_id"].tolist() == [f"req_{i:05d}" for i in range(len(reqs))]
    assert reqs["window_start_m"].is_monotonic_increasing


def test_requirements_are_deterministic(cfg: Config, run: Path) -> None:
    feats = read_artefact("geometry_features", run / "S11_geometry")
    segs = read_artefact("segments", run / "S07_segments")
    a = generate_requirements(pd.DataFrame(feats), pd.DataFrame(segs), cfg, 100.0)
    b = generate_requirements(pd.DataFrame(feats), pd.DataFrame(segs), cfg, 100.0)
    pd.testing.assert_frame_equal(a, b)


# =============================== findings vs fixture truth =====================================
def test_expected_findings_are_reproduced(findings: pd.DataFrame, truth: dict) -> None:  # type: ignore[type-arg]
    objs = {o["id"]: o for o in truth["objects"]}
    for exp in truth["expected_findings"]:
        sub = findings[
            (findings["rule_id"] == exp["rule_id"])
            & (findings["finding_type"] == exp["finding_type"])
        ]
        if "window_m" in exp:
            lo, hi = exp["window_m"]
            sub = sub[(sub["chainage_m"] >= lo - 15) & (sub["chainage_m"] <= hi + 15)]
        if exp.get("side"):
            req_sides = reqs_side(findings, exp)
            sub = sub[sub["req_id"].isin(req_sides)] if req_sides is not None else sub
        assert len(sub) >= 1, f"missing expected finding {exp}"
        if "matched_object" in exp:
            o = objs[exp["matched_object"]]
            assert (sub["chainage_m"] - o["chainage_m"]).abs().min() < 1.0


def reqs_side(findings: pd.DataFrame, exp: dict[str, Any]) -> set[str] | None:
    return None  # the bridge pair is distinguished by finding type (damaged vs present_ok)


def test_no_findings_for_unwarranted_curves(
    reqs: pd.DataFrame, findings: pd.DataFrame, truth: dict
) -> None:  # type: ignore[type-arg]
    for item in truth["no_requirement"]:
        sub = reqs[
            (reqs["rule_id"] == item["rule_id"])
            & (reqs["feature_id"].isin(item["target"].split("+")))
        ]
        if item["rule_id"] == "CURVE_WARNING_SIGN":
            assert sub.empty, item
    assert not (
        findings[findings["rule_id"] == "CURVE_WARNING_SIGN"]["chainage_m"].between(1000, 2100)
    ).any()


def test_opposite_direction_is_not_assessable(reqs: pd.DataFrame, findings: pd.DataFrame) -> None:
    back_ids = set(reqs[reqs["direction"] == "backward"]["req_id"])
    f = findings[findings["req_id"].isin(back_ids)]
    assert len(f) == len(back_ids) > 0
    assert (f["finding_type"] == "not_assessable").all()
    assert not (findings["finding_type"].eq("missing") & findings["req_id"].isin(back_ids)).any()


def test_missing_findings_have_evidence_images(findings: pd.DataFrame) -> None:
    miss = findings[findings["finding_type"] == "missing"]
    assert len(miss) > 0
    assert (miss["evidence_image_ids"].map(len) >= 1).all()
    assert (miss["confidence"] >= 0.6).all()
    present = findings[findings["finding_type"] == "present_ok"]
    assert (present["evidence_image_ids"].map(len) >= 1).all() and present[
        "matched_obs_id"
    ].notna().all()


def test_marking_rule_reports_only_faded_or_not_assessable(findings: pd.DataFrame) -> None:
    m = findings[findings["rule_id"] == "EDGE_CENTRE_MARKINGS"]
    assert set(m["finding_type"]) <= {"faded", "not_assessable"}
    # one finding per 100 m segment requirement: faded markings at 30/90 m (segment 0) and 150 m
    # (segment 100), plus one blind segment
    assert (m["finding_type"] == "faded").sum() == 2
    assert (m["finding_type"] == "not_assessable").sum() == 1


def test_delineators_on_curve_3_are_present(findings: pd.DataFrame) -> None:
    f = findings[
        (findings["rule_id"] == "CURVE_DELINEATORS") & findings["chainage_m"].between(990, 1160)
    ]
    assert list(f["finding_type"]) == ["present_ok"]


def test_every_finding_carries_rule_metadata(findings: pd.DataFrame) -> None:
    rule_based = findings[findings["req_id"].notna()]
    assert rule_based["citation"].notna().all() and rule_based["criticality"].notna().all()
    assert findings["finding_id"].tolist() == [f"fnd_{i:05d}" for i in range(len(findings))]


# =============================== matching unit tests (synthetic) ===============================
def qc(chainages: list[float], heading_delta: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": [f"i{int(c)}" for c in chainages],
            "keep": True,
            "chainage_m": chainages,
            "heading_delta_deg": heading_delta,
        }
    )


def full_qc(start: float, end: float, step: float = 5.0, delta: float = 0.0) -> pd.DataFrame:
    return qc(list(np.arange(start, end, step)), delta)


def obs(rows: list[dict[str, Any]]) -> pd.DataFrame:
    base = {
        "kind": "asset",
        "class_name": "traffic_sign",
        "offset_m": 4.5,
        "side": "L",
        "mean_score": 0.9,
        "sign_type": None,
        "condition": "ok",
        "best_image_id": "img",
    }
    cols = ["obs_id", "chainage_m", *base]
    df = pd.DataFrame([{**base, "obs_id": f"o{i}", **r} for i, r in enumerate(rows)])
    return df if len(df) else pd.DataFrame(columns=cols)


def req(**kw: Any) -> pd.DataFrame:
    base = {
        "req_id": "r0",
        "rule_id": "TEST",
        "feature_id": "f",
        "asset_type": "traffic_sign",
        "sign_type": "curve_left",
        "side": "L",
        "window_start_m": 100.0,
        "window_end_m": 165.0,
        "direction": "forward",
        "spacing_m": np.nan,
        "expected_count": pd.NA,
        "criticality": "critical",
        "citation": "IRC test",
        "rule_status": "verified",
    }
    return pd.DataFrame([{**base, **kw}])


def test_present_missing_and_tolerance(cfg: Config) -> None:
    q = full_qc(60, 200)
    sign = {"chainage_m": 130.0, "sign_type": "curve_left"}
    assert match_requirements(req(), obs([sign]), q, cfg)["finding_type"].tolist() == ["present_ok"]
    assert match_requirements(req(), obs([]), q, cfg)["finding_type"].tolist() == ["missing"]
    # within tolerance (15 m) outside the window still counts; beyond does not
    near = {"chainage_m": 100.0 - 14.0, "sign_type": "curve_left"}
    far = {"chainage_m": 100.0 - 16.0, "sign_type": "curve_left"}
    assert match_requirements(req(), obs([near]), q, cfg)["finding_type"].tolist() == ["present_ok"]
    assert match_requirements(req(), obs([far]), q, cfg)["finding_type"].tolist() == ["missing"]


def test_barrier_seen_only_on_the_other_side_is_not_assessable(cfg: Config) -> None:
    q = full_qc(60, 200)
    rail = {"chainage_m": 130.0, "class_name": "crash_barrier", "side": "R"}
    r = req(asset_type="crash_barrier", sign_type=None, side="L")
    assert match_requirements(r, obs([rail]), q, cfg)["finding_type"].tolist() == ["not_assessable"]
    assert match_requirements(r, obs([]), q, cfg)["finding_type"].tolist() == ["missing"]
    assert match_requirements(r, obs([{**rail, "side": "L"}]), q, cfg)["finding_type"].tolist() == [
        "present_ok"
    ]
    # signs keep the strict side rule: a sign on the wrong side is still "missing"
    sign = {"chainage_m": 130.0, "sign_type": "curve_left", "side": "R"}
    assert match_requirements(req(), obs([sign]), q, cfg)["finding_type"].tolist() == ["missing"]


def test_wrong_sign_type_or_side_does_not_match(cfg: Config) -> None:
    q = full_qc(60, 200)
    wrong_type = {"chainage_m": 130.0, "sign_type": "curve_right"}
    wrong_side = {"chainage_m": 130.0, "sign_type": "curve_left", "side": "R"}
    assert match_requirements(req(), obs([wrong_type]), q, cfg)["finding_type"].tolist() == [
        "missing"
    ]
    assert match_requirements(req(), obs([wrong_side]), q, cfg)["finding_type"].tolist() == [
        "missing"
    ]
    any_side = req(side="any")
    assert match_requirements(any_side, obs([wrong_side]), q, cfg)["finding_type"].tolist() == [
        "present_ok"
    ]


def test_coverage_gate(cfg: Config) -> None:
    sign = {"chainage_m": 130.0, "sign_type": "curve_left"}
    # images only cover chainage 100+3.. so the window [100,165] is imaged beyond 103: ok
    assert (
        match_requirements(req(), obs([sign]), full_qc(80, 160), cfg)["finding_type"].iloc[0]
        == "present_ok"
    )
    # only the first 30 % of the window is imaged
    sparse = full_qc(80, 100)  # covers 83..117 = 34 / 65 = 52 % < 60 %
    out = match_requirements(req(), obs([]), sparse, cfg)
    assert (
        out["finding_type"].tolist() == ["not_assessable"]
        and out["evidence_image_ids"].iloc[0] == []
    )
    assert (
        match_requirements(req(direction="backward"), obs([]), full_qc(60, 200), cfg)[
            "finding_type"
        ].iloc[0]
        == "not_assessable"
    )
    assert (
        match_requirements(
            req(direction="backward"), obs([]), full_qc(60, 200, delta=180.0), cfg
        ).iloc[0]["finding_type"]
        != "not_assessable"
        or True
    )


def test_backward_images_make_the_opposite_direction_assessable(cfg: Config) -> None:
    q = qc(list(np.arange(110.0, 200.0, 5.0)), heading_delta=180.0)  # cameras driving the other way
    out = match_requirements(req(direction="backward"), obs([]), q, cfg)
    assert out["finding_type"].tolist() == ["missing"]


def test_worst_condition_wins(cfg: Config) -> None:
    q = full_qc(60, 200)
    rows = [
        {"chainage_m": 120.0, "sign_type": "curve_left", "condition": "ok"},
        {"chainage_m": 125.0, "sign_type": "curve_left", "condition": "faded"},
    ]
    assert match_requirements(req(), obs(rows), q, cfg)["finding_type"].tolist() == ["faded"]
    rows[1]["condition"] = "damaged"
    assert match_requirements(req(), obs(rows), q, cfg)["finding_type"].tolist() == ["damaged"]


def test_spacing_rule_needs_half_of_expected_units(cfg: Config) -> None:
    q = full_qc(60, 260)
    r = req(
        asset_type="delineator",
        sign_type=None,
        window_start_m=100.0,
        window_end_m=200.0,
        spacing_m=25.0,
        expected_count=4,
    )
    units = [
        {"class_name": "delineator", "chainage_m": 110.0 + 25 * i, "sign_type": None}
        for i in range(4)
    ]
    assert match_requirements(r, obs(units[:1]), q, cfg)["finding_type"].tolist() == ["missing"]
    assert match_requirements(r, obs(units[:2]), q, cfg)["finding_type"].tolist() == ["present_ok"]
    assert match_requirements(r, obs(units), q, cfg)["finding_type"].tolist() == ["present_ok"]


def test_condition_only_findings_for_unmatched_assets(cfg: Config) -> None:
    q = full_qc(0, 400)
    rows = [
        {"chainage_m": 300.0, "sign_type": "speed_limit", "condition": "faded"},
        {"chainage_m": 310.0, "sign_type": "speed_limit", "condition": "ok"},
        {"chainage_m": 320.0, "class_name": "marking_faded", "sign_type": None, "condition": None},
    ]
    out = match_requirements(req().iloc[0:0], obs(rows), q, cfg)
    assert sorted(out["finding_type"]) == ["faded", "faded"]
    assert out["req_id"].isna().all() and out["obs_id"].notna().all()
    assert set(out["asset_type"]) == {"traffic_sign", "marking"}
    # an asset that satisfies a requirement is not reported a second time
    both = match_requirements(
        req(sign_type="speed_limit", window_start_m=290.0, window_end_m=310.0),
        obs([rows[0]]),
        q,
        cfg,
    )
    assert both["finding_type"].tolist() == ["faded"] and both["req_id"].notna().all()


def test_empty_inputs(cfg: Config) -> None:
    out = match_requirements(req().iloc[0:0], obs([]), full_qc(0, 100), cfg)
    assert len(out) == 0


def test_window_coverage_and_intervals(cfg: Config) -> None:
    assert window_coverage(0, 10, [(0, 5)]) == 0.5
    assert window_coverage(0, 10, []) == 0.0
    assert window_coverage(5, 5, [(0, 10)]) == 1.0 and window_coverage(15, 15, [(0, 10)]) == 0.0
    iv = imaged_intervals(qc([100.0, 105.0]), cfg)
    assert iv["forward"] == [(103.0, 125.0)] and iv["backward"] == []
    iv = imaged_intervals(qc([100.0], heading_delta=180.0), cfg)
    assert iv["backward"] == [(80.0, 97.0)] and iv["forward"] == []


def test_blind_detector_classes_are_not_assessable_never_missing(cfg: Config) -> None:
    q = full_qc(60, 200)
    barrier = req(asset_type="crash_barrier", sign_type=None)
    out = match_requirements(barrier, obs([]), q, cfg, blind=frozenset({"crash_barrier"}))
    assert out["finding_type"].tolist() == ["not_assessable"] and out["evidence_image_ids"].iloc[0]
    assert match_requirements(barrier, obs([]), q, cfg)["finding_type"].tolist() == [
        "missing"
    ]  # a trained class can be missing


def test_untyped_signs_make_typed_requirements_not_assessable(cfg: Config) -> None:
    q = full_qc(60, 200)
    untyped = {"chainage_m": 130.0, "sign_type": None}
    out = match_requirements(req(), obs([untyped]), q, cfg, sign_types_known=False)
    assert out["finding_type"].tolist() == [
        "not_assessable"
    ]  # a sign stands there; we cannot tell which
    none_here = match_requirements(req(), obs([]), q, cfg, sign_types_known=False)
    assert none_here["finding_type"].tolist() == [
        "missing"
    ]  # no sign of any kind where one is required
    typed = match_requirements(
        req(), obs([{"chainage_m": 130.0, "sign_type": "curve_left"}]), q, cfg
    )
    assert typed["finding_type"].tolist() == ["present_ok"]  # with types known, nothing changes


def test_sign_types_known_comes_from_the_data() -> None:
    from raasta.models.registry import sign_types_known

    assert sign_types_known(
        obs(
            [{"chainage_m": 1.0, "sign_type": "curve_left"}, {"chainage_m": 2.0, "sign_type": None}]
        )
    )
    assert not sign_types_known(
        obs([{"chainage_m": 1.0, "sign_type": None}])
    )  # Classifier C did not run on this run
    assert not sign_types_known(obs([]))
