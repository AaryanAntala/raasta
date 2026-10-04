"""Tests for the pre-monsoon scenario (D12) and the re-survey list (D13)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.economics.candidates import build_interventions
from raasta.reporting.monsoon import build_monsoon_readiness, monsoon_summary, monsoon_timing
from raasta.reporting.resurvey import build_resurvey
from raasta.stages import build_registry

AS_OF = date(2026, 10, 2)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def run(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    m = RunManager(tmp_path_factory.mktemp("data"), build_registry(), cfg, "synthetic")
    m.execute()
    return m.run_dir


def read(run: Path, stage: str, name: str) -> pd.DataFrame:
    return pd.DataFrame(read_artefact(name, run / stage))


# ------------------------------------------------------------------ timing and readiness
@pytest.mark.parametrize(
    ("as_of", "onset", "end", "complete_by"),
    [
        (date(2026, 10, 2), 8, 12, 7),  # after this year's monsoon: next June to next September
        (date(2027, 2, 1), 4, 8, 3),
        (date(2027, 7, 15), 11, 15, 10),  # during a monsoon: next year's, not the one in progress
    ],
)
def test_monsoon_timing(cfg: Config, as_of: date, onset: int, end: int, complete_by: int) -> None:
    t = monsoon_timing(as_of, cfg)
    assert (t["months_to_onset"], t["months_to_end"], t["works_complete_by_month"]) == (
        onset,
        end,
        complete_by,
    )


def test_works_complete_by_is_never_negative(cfg: Config) -> None:
    assert monsoon_timing(date(2027, 5, 31), cfg)["works_complete_by_month"] >= 0


def frames(
    ratings: list[float | None], p: list[float | None], left: list[str], right: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = [f"seg_{i:05d}" for i in range(len(ratings))]
    distress = pd.DataFrame({"segment_id": ids, "rating_irc_norm": ratings})
    forecast = pd.DataFrame(
        {"segment_id": ids, "horizon_label": "monsoon_end", "p_below_2": p}
    ).dropna(subset=["p_below_2"])
    drain = pd.DataFrame(
        [
            {"segment_id": i, "side": s, "state": st}
            for i, a, b in zip(ids, left, right, strict=True)
            for s, st in (("L", a), ("R", b))
        ]
    )
    return forecast, distress, drain


def test_hotspot_needs_a_bad_drain_and_a_weak_or_at_risk_segment(cfg: Config) -> None:
    hot = cfg.forecast.hotspot_p
    forecast, distress, drain = frames(
        ratings=[2.9, 2.9, 1.8, 2.9, 2.9, 1.8, None],
        p=[0.0, hot, 0.0, hot + 0.1, 0.0, 0.0, None],
        left=[
            "drain_blocked",
            "drain_blocked",
            "drain_blocked",
            "drain_clear",
            "drain_clear",
            "no_drain_visible",
            "not_visible",
        ],
        right=["drain_clear"] * 6 + ["not_visible"],
    )
    r = build_monsoon_readiness(forecast, distress, drain, cfg)
    assert list(r["hotspot"]) == [False, True, True, False, False, True, False]
    assert r["p_below_2_monsoon_end"].isna().tolist()[-1]
    assert (
        list(r["drain_state_left"])[-1] == "not_visible"
    )  # unseen drains are neither blocked nor fine


def test_not_assessable_segment_is_never_a_hotspot(cfg: Config) -> None:
    forecast, distress, drain = frames([None], [None], ["drain_blocked"], ["drain_blocked"])
    assert not build_monsoon_readiness(forecast, distress, drain, cfg)["hotspot"].any()


def test_summary_reports_assessed_km_and_drain_cost() -> None:
    readiness = pd.DataFrame(
        {
            "segment_id": ["a", "b", "c"],
            "p_below_2_monsoon_end": [0.1, 0.0, None],
            "drain_state_left": ["drain_blocked", "drain_clear", "not_visible"],
            "drain_state_right": ["drain_clear", "no_drain_visible", "not_visible"],
            "hotspot": [True, False, False],
        }
    )
    iv = pd.DataFrame(
        {
            "treatment_code": ["DRAIN_CLEAR", "SIGN_INSTALL"],
            "cost_inr": [25000.0, 3000.0],
            "benefit_pav_inr": [2000.0, 0.0],
        }
    )
    s = monsoon_summary(readiness, iv, {"a": 100.0, "b": 100.0, "c": 100.0})
    assert s["assessed_km"] == pytest.approx(0.2)  # the segment the imagery cannot see is excluded
    assert s["km_with_blocked_or_missing_drains"] == pytest.approx(0.2)
    assert (s["n_segments_with_blocked_drains"], s["n_hotspots"]) == (1, 1)
    assert (
        s["cost_to_clear_blocked_drains_inr"] == 25000.0
        and s["avoided_damage_benefit_inr"] == 2000.0
    )


# ------------------------------------------------------------------ fixture run, both scenarios
def test_readiness_on_fixture_matches_drainage_truth(run: Path) -> None:
    r = read(run, "S10_forecast", "monsoon_readiness")
    d = read(run, "S09_drainage", "segment_drainage")
    assert len(r) == len(read(run, "S07_segments", "segments"))
    blocked_truth = {(x.segment_id, x.side) for x in d.itertuples() if x.state == "drain_blocked"}
    blocked_out = {
        (x.segment_id, s)
        for x in r.itertuples()
        for s, st in (("L", x.drain_state_left), ("R", x.drain_state_right))
        if st == "drain_blocked"
    }
    assert blocked_out == blocked_truth and len(blocked_truth) == 3
    assert r.loc[r["segment_id"] == "seg_01100", "p_below_2_monsoon_end"].isna().all()


def test_blocked_drains_are_must_do_only_before_the_monsoon(run: Path) -> None:
    std = read(run, "S14_interventions", "interventions")
    mon = read(run, "S14_interventions", "interventions_monsoon")
    d_std = std[std["treatment_code"] == "DRAIN_CLEAR"]
    d_mon = mon[mon["treatment_code"] == "DRAIN_CLEAR"]
    assert len(d_std) == len(d_mon) == 3
    assert not d_std["must_do"].any() and d_mon["must_do"].all()
    assert int(mon["must_do"].sum()) == int(std["must_do"].sum()) + 3


def test_drain_must_do_is_funded_before_anything_else_when_budget_is_tight(run: Path) -> None:
    plans = read(run, "S15_plans", "plans")
    mon = read(run, "S14_interventions", "interventions_monsoon")
    drains = set(mon[mon["treatment_code"] == "DRAIN_CLEAR"]["iv_id"])
    forced = set(mon[mon["must_do"]]["iv_id"])
    cost = mon[mon["must_do"]]["cost_inr"].sum()
    for p in plans[plans["scenario"] == "pre_monsoon"].itertuples():
        params = json.loads(p.params)
        if p.budget_inr >= cost:
            assert forced <= set(p.selected_iv_ids) and drains <= set(p.selected_iv_ids)
            assert params["status"] in ("optimal", "feasible")
        else:
            assert params["status"] == "must_do_exceeds_budget" and params["shortfall_inr"] > 0


def test_plan_params_carry_monsoon_timing(run: Path, cfg: Config) -> None:
    plans = read(run, "S15_plans", "plans")
    expected = monsoon_timing(AS_OF, cfg)
    for p in plans[plans["scenario"] == "pre_monsoon"].itertuples():
        params = json.loads(p.params)
        assert {k: params[k] for k in expected} == expected
    for p in plans[plans["scenario"] == "standard"].itertuples():
        assert "months_to_onset" not in json.loads(p.params)


def test_both_scenarios_have_frontiers_and_sensitivity(run: Path) -> None:
    fr = read(run, "S15_plans", "frontier")
    sens = read(run, "S15_plans", "sensitivity")
    assert set(fr["scenario"]) == set(sens["scenario"]) == {"standard", "pre_monsoon"}
    assert (
        fr.groupby("scenario").size().eq(25).all() and sens.groupby("scenario").size().eq(6).all()
    )
    assert sens.groupby("scenario")["assumption"].apply(tuple).nunique() == 1


def test_monsoon_horizon_other_than_a_year(run: Path, cfg: Config) -> None:
    """A monsoon that ends 15 months out must run (the simulation has monthly horizons to 24)."""
    args = (
        read(run, "S08_health", "segment_distress"),
        read(run, "S09_drainage", "segment_drainage"),
        read(run, "S07_segments", "segments"),
        read(run, "S05_observations", "observations"),
        read(run, "S13_findings", "findings"),
        read(run, "S12_requirements", "requirements"),
        read(run, "S11_geometry", "geometry_features"),
        read(run, "S06_centreline", "centreline"),
        cfg,
        AS_OF,
        7,
    )
    a = build_interventions(*args, horizon_months=15, scenario="pre_monsoon")
    b = build_interventions(*args, horizon_months=15, scenario="pre_monsoon")
    assert len(a) > 0 and a["benefit_pav_inr"].equals(b["benefit_pav_inr"])  # reproducible
    assert a[a["treatment_code"] == "DRAIN_CLEAR"]["must_do"].all()


# ------------------------------------------------------------------ re-survey: constructed cases
def segs(coverage: list[float], gate: float = 0.6) -> pd.DataFrame:
    n = len(coverage)
    return pd.DataFrame(
        {
            "segment_id": [f"seg_{i * 100:05d}" for i in range(n)],
            "ch_start_m": [i * 100.0 for i in range(n)],
            "ch_end_m": [(i + 1) * 100.0 for i in range(n)],
            "coverage_frac": coverage,
            "assessable": [c >= gate for c in coverage],
        }
    )


def images_qc(
    chainages: list[float],
    *,
    heading_delta: float = 0.0,
    captured: str = "2026-06-01",
    keep: bool = True,
    reason: str | None = None,
    start: int = 0,
):
    ids = [f"im_{start + i:04d}" for i in range(len(chainages))]
    images = pd.DataFrame({"image_id": ids, "captured_at": pd.Timestamp(captured, tz="UTC")})
    qc = pd.DataFrame(
        {
            "image_id": ids,
            "keep": keep,
            "reason": reason,
            "chainage_m": chainages,
            "heading_delta_deg": heading_delta,
        }
    )
    return images, qc


def empty_findings() -> pd.DataFrame:
    return pd.DataFrame(columns=["finding_id", "req_id", "finding_type", "criticality"])


def empty_reqs() -> pd.DataFrame:
    return pd.DataFrame(columns=["req_id", "window_start_m", "window_end_m", "direction"])


def survey(cfg: Config, **kw):  # type: ignore[no-untyped-def]
    cover = list(range(-5, 600, 5))
    return images_qc([float(c) for c in cover], **kw)


def test_well_covered_corridor_has_nothing_to_resurvey(cfg: Config) -> None:
    im, qc = survey(cfg)
    out = build_resurvey(segs([1.0] * 5), empty_reqs(), empty_findings(), im, qc, AS_OF, cfg)
    assert out.empty


def test_gap_in_imagery_is_no_images_and_partial_is_low_coverage(cfg: Config) -> None:
    im, qc = survey(cfg)
    qc = qc.copy()
    qc.loc[(qc["chainage_m"] > 95) & (qc["chainage_m"] < 330), "keep"] = False
    s = segs([1.0, 0.0, 0.0, 0.3, 1.0])
    out = build_resurvey(s, empty_reqs(), empty_findings(), im, qc, AS_OF, cfg)
    assert len(out) == 1
    row = out.iloc[0]
    assert (row.ch_start_m, row.ch_end_m) == (100.0, 400.0)
    assert row.reasons == ["no_images", "low_coverage"]
    assert row.coverage_frac == pytest.approx(0.1)
    assert "no usable imagery" in row.recommended_action and "not imaged" in row.recommended_action


def test_poor_quality_images_are_named(cfg: Config) -> None:
    im, qc = survey(cfg)
    bad_im, bad_qc = images_qc([210.0, 215.0], keep=False, reason="too_blurry", start=1000)
    im, qc = pd.concat([im, bad_im], ignore_index=True), pd.concat([qc, bad_qc], ignore_index=True)
    qc.loc[(qc["chainage_m"] > 150) & (qc["chainage_m"] < 300) & qc["keep"], "keep"] = False
    out = build_resurvey(
        segs([1.0, 1.0, 0.0, 1.0, 1.0]), empty_reqs(), empty_findings(), im, qc, AS_OF, cfg
    )
    assert "poor_quality" in out.iloc[0].reasons and "daylight" in out.iloc[0].recommended_action


def test_outdated_imagery_is_flagged_but_only_past_the_age_limit(cfg: Config) -> None:
    old_im, old_qc = survey(cfg, captured="2022-01-01")
    out = build_resurvey(
        segs([1.0] * 5), empty_reqs(), empty_findings(), old_im, old_qc, AS_OF, cfg
    )
    assert len(out) == 1 and out.iloc[0].reasons == ["outdated"] and out.iloc[0].length_m == 500.0
    assert "3 years" in out.iloc[0].recommended_action
    fresh_im, fresh_qc = survey(cfg, captured="2024-11-01")  # under three years
    assert build_resurvey(
        segs([1.0] * 5), empty_reqs(), empty_findings(), fresh_im, fresh_qc, AS_OF, cfg
    ).empty


def requirement(rid: str, lo: float, hi: float, direction: str) -> dict:  # type: ignore[type-arg]
    return {"req_id": rid, "window_start_m": lo, "window_end_m": hi, "direction": direction}


def na_finding(rid: str, criticality: str) -> dict:  # type: ignore[type-arg]
    return {
        "finding_id": f"f_{rid}",
        "req_id": rid,
        "finding_type": "not_assessable",
        "criticality": criticality,
    }


def test_opposite_direction_requirement_is_single_direction_and_ranked_by_criticality(
    cfg: Config,
) -> None:
    im, qc = survey(cfg)
    reqs = pd.DataFrame(
        [
            requirement("r1", 40, 90, "backward"),
            requirement("r2", 330, 400, "backward"),
            requirement("r3", 330, 400, "backward"),
        ]
    )
    finds = pd.DataFrame(
        [na_finding("r1", "advisory"), na_finding("r2", "critical"), na_finding("r3", "critical")]
    )
    out = build_resurvey(segs([1.0] * 5), reqs, finds, im, qc, AS_OF, cfg)
    assert list(out["reasons"].map(tuple)) == [("single_direction",)] * 2
    assert list(out["n_critical_requirements_blocked"]) == [2, 0]  # most critical first
    assert list(out["ch_start_m"]) == [330.0, 40.0]
    assert out.iloc[0].recommended_action == "Survey in the opposite direction"


def test_requirement_with_no_coverage_at_all_is_no_images(cfg: Config) -> None:
    im, qc = survey(cfg)
    reqs = pd.DataFrame([requirement("r1", 800, 850, "forward")])
    out = build_resurvey(
        segs([1.0] * 5), reqs, pd.DataFrame([na_finding("r1", "critical")]), im, qc, AS_OF, cfg
    )
    assert out.iloc[0].reasons == ["no_images"] and out.iloc[0].n_critical_requirements_blocked == 1


def test_nearby_blind_spots_merge_only_within_the_gap(cfg: Config) -> None:
    im, qc = survey(cfg)
    gap = cfg.pipeline.resurvey.merge_gap_m
    reqs = pd.DataFrame(
        [
            requirement("a", 100, 150, "backward"),
            requirement("b", 150 + gap, 250, "backward"),  # exactly the gap away: merged
            requirement("c", 250 + gap + 1, 400, "backward"),  # one metre further: separate
        ]
    )
    finds = pd.DataFrame([na_finding(r, "major") for r in "abc"])
    out = build_resurvey(segs([1.0] * 5), reqs, finds, im, qc, AS_OF, cfg).sort_values("ch_start_m")
    assert list(zip(out["ch_start_m"], out["ch_end_m"], strict=True)) == [
        (100.0, 250.0),
        (301.0, 400.0),
    ]


def test_resurvey_output_is_deterministic_and_has_contract_columns(cfg: Config) -> None:
    from raasta.core.contracts import columns

    im, qc = survey(cfg, captured="2022-01-01")
    a = build_resurvey(
        segs([1.0, 0.0, 0.5, 1.0, 1.0]), empty_reqs(), empty_findings(), im, qc, AS_OF, cfg
    )
    b = build_resurvey(
        segs([1.0, 0.0, 0.5, 1.0, 1.0]), empty_reqs(), empty_findings(), im, qc, AS_OF, cfg
    )
    assert list(a.columns) == [c.name for c in columns("resurvey")] and a.equals(b)


# ------------------------------------------------------------------ re-survey: fixture truth
def test_resurvey_on_fixture(run: Path) -> None:
    out = read(run, "S18_resurvey", "resurvey")
    truth = read(run, "S13_findings", "findings")
    na = truth[truth["finding_type"] == "not_assessable"]
    assert len(out) == 4
    assert (
        out["n_critical_requirements_blocked"].sum()
        == int((na["criticality"] == "critical").sum())
        == 2
    )
    assert list(out["n_critical_requirements_blocked"]) == sorted(
        out["n_critical_requirements_blocked"], reverse=True
    )
    low = out[out["reasons"].map(lambda r: "low_coverage" in r)].iloc[0]
    assert (low.ch_start_m, low.ch_end_m) == (1100.0, 1200.0) and low.coverage_frac < 0.6
    single = out[out["reasons"].map(lambda r: tuple(r) == ("single_direction",))]
    assert len(single) == 3
    assert out["last_capture_date"].notna().all()
    for w in na["chainage_m"]:  # every not-assessable finding lies inside a listed stretch
        assert ((out["ch_start_m"] <= w) & (w <= out["ch_end_m"])).any()
