"""Tests for costs, benefits and candidate works (task D10, PLAN §8.9, ADR-008)."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, ConfigError, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.economics import pavement as pav
from raasta.economics import safety
from raasta.economics.candidates import build_interventions
from raasta.forecast.horizons import monsoon_horizons  # noqa: F401
from raasta.forecast.montecarlo import ForecastInputs, SimResult
from raasta.stages import build_registry
from raasta.stages.s08_health import rate_segment


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


# =============================== safety benefit ================================================
def test_cost_per_fsi_by_hand(cfg: Config) -> None:
    # VSL = 70 * 234,859 = 16,440,130; cost = VSL * (0.3 + 0.7 * 0.25) = 7,809,061.75
    assert safety.cost_per_fsi(cfg) == pytest.approx(7_809_061.75)
    assert safety.cost_per_fsi(cfg, 60) == pytest.approx(7_809_061.75 * 60 / 70)


def test_asset_benefit_by_hand(cfg: Config) -> None:
    # curve sign (CMF 0.78) on a 110 m curve, multiplier 2.0: 1.41 * 0.11 * 2 * 0.22 * 7.81 M
    mean, lo, hi = safety.asset_benefit("curve_sign", 110.0, 2.0, False, cfg)
    assert mean == pytest.approx(1.41 * 0.11 * 2.0 * 0.22 * 7_809_061.75)
    assert lo <= mean <= hi and lo > 0
    # lo uses the weakest effect (CMF 0.82) and VSL x60, hi the strongest (0.75) and VSL x80
    assert lo == pytest.approx(1.41 * 0.11 * 2.0 * 0.18 * 7_809_061.75 * 60 / 70)
    assert hi == pytest.approx(1.41 * 0.11 * 2.0 * 0.25 * 7_809_061.75 * 80 / 70)


def test_degraded_replacement_recovers_only_the_lost_share(cfg: Config) -> None:
    full = safety.asset_benefit("other_sign", 100.0, 1.0, False, cfg)[0]
    replaced = safety.asset_benefit("other_sign", 100.0, 1.0, True, cfg)[0]
    assert replaced == pytest.approx(full * cfg.safety.degraded_effect_loss.value)


def test_benefit_scales_with_exposure_and_never_goes_negative(cfg: Config) -> None:
    a = safety.asset_benefit("barrier", 100.0, 1.0, False, cfg)[0]
    assert safety.asset_benefit("barrier", 200.0, 1.0, False, cfg)[0] == pytest.approx(2 * a)
    assert safety.asset_benefit("barrier", 100.0, 3.0, False, cfg)[0] == pytest.approx(3 * a)
    mean, lo, hi = safety.asset_benefit("chevron", 100.0, 1.0, False, cfg)  # CMF range 0.41-1.92
    assert lo == 0.0 and hi > mean > 0  # a harmful CMF in the literature is clamped at no benefit


def test_geometry_multiplier(cfg: Config) -> None:
    m = cfg.safety.risk_multipliers
    assert safety.geometry_multiplier([], cfg) == m["baseline"].value
    assert safety.geometry_multiplier([("curve", True)], cfg) == m["sharp_curve"].value
    assert safety.geometry_multiplier([("curve", False)], cfg) == m["baseline"].value
    assert safety.geometry_multiplier([("junction", False), ("curve", True)], cfg) == max(
        m["junction"].value, m["sharp_curve"].value
    )
    assert safety.geometry_multiplier([("bridge", False)], cfg) == m["bridge_approach"].value


# =============================== pavement economics ============================================
def mk_inputs(
    cracking=(8.0,), ravelling=(0.0,), potholes=(0.0,), patching=(0.0,), df=(2.0,)
) -> ForecastInputs:  # type: ignore[no-untyped-def]
    n = len(cracking)
    return ForecastInputs(
        segment_ids=[f"s{i}" for i in range(n)],
        cracking=np.array(cracking, float),
        ravelling=np.array(ravelling, float),
        potholes=np.array(potholes, float),
        patching=np.array(patching, float),
        drainage_df=np.array(df, float),
        drainage_unknown=np.zeros(n, bool),
        highway_class="primary",
        mmp=100.0,
        horizons_years={"0": 0.0},
    )


def test_apply_treatment_effects(cfg: Config) -> None:
    inp = mk_inputs(
        cracking=(8.0, 8.0),
        ravelling=(3.0, 3.0),
        potholes=(0.5, 0.5),
        patching=(1.0, 1.0),
        df=(3.5, 3.5),
    )
    one = np.array([True, False])
    seal = pav.apply_treatment(inp, "CRACK_SEAL", one, cfg)
    assert seal.crack_progression_factor is not None and list(seal.crack_progression_factor) == [
        0.6,
        1.0,
    ]
    assert list(seal.cracking) == [8.0, 8.0]  # sealing does not remove cracks
    micro = pav.apply_treatment(inp, "MICRO_SURF", one, cfg)
    assert list(micro.cracking) == [0.0, 8.0] and list(micro.ravelling) == [0.0, 3.0]
    assert (
        micro.fresh_life is not None
        and micro.fresh_life[0] == 0.5
        and np.isnan(micro.fresh_life[1])
    )
    patch = pav.apply_treatment(inp, "POTHOLE_PATCH", one, cfg)
    assert patch.potholes[0] == 0.0 and patch.potholes[1] == 0.5
    assert patch.patching[0] == pytest.approx(
        1.0 + 0.5 / cfg.pipeline.projection.pothole_ellipse_factor
    )
    renew = pav.apply_treatment(inp, "RENEWAL_BC_30_40", one, cfg)
    assert (renew.cracking[0], renew.ravelling[0], renew.potholes[0], renew.patching[0]) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )
    assert renew.fresh_life[0] == 1.0  # type: ignore[index]
    drain = pav.apply_treatment(inp, "DRAIN_CLEAR", one, cfg)
    assert list(drain.drainage_df) == [1.5, 3.5]
    custom = pav.apply_treatment(inp, "DRAIN_CLEAR", one, cfg, df_after=np.array([2.5, 9.0]))
    assert list(custom.drainage_df) == [2.5, 3.5]
    assert list(inp.cracking) == [8.0, 8.0]  # the original is untouched


def test_zero_effect_treatment_has_exactly_zero_benefit(cfg: Config) -> None:
    """Common random numbers: an unchanged scenario reproduces the untreated draws exactly."""
    inp = mk_inputs(cracking=(8.0, 0.0), ravelling=(1.0, 0.0))
    base, treated = pav.run_scenarios(inp, {"noop": inp}, cfg, seed=5)
    np.testing.assert_array_equal(base.rating["12"], treated["noop"].rating["12"])
    area, costs = 700.0, pav.segment_costs(700.0, cfg)
    diff = pav.future_cost(base, 0, "12", area, costs, cfg) - pav.future_cost(
        treated["noop"], 0, "12", area, costs, cfg
    )
    assert np.all(diff == 0.0)


def test_segment_costs_and_future_cost(cfg: Config) -> None:
    costs = pav.segment_costs(700.0, cfg)
    assert (
        costs.renewal == pytest.approx(700 * 338.54)
        and costs.strengthen == 700 * 1200
        and costs.patch_per_m2 == 334.3
    )

    def sim(rating: list[float], potholes: list[float]) -> SimResult:
        r = SimResult(labels=["12"])
        r.rating["12"] = np.array(rating)[:, None]
        r.potholes["12"] = np.array(potholes)[:, None]
        return r

    c = pav.future_cost(sim([3.0, 2.0, 1.0], [0.0, 0.0, 0.0]), 0, "12", 700.0, costs, cfg)
    assert list(c) == [0.0, costs.renewal, costs.strengthen]  # 2.0 needs renewal, 1.0 strengthening
    # 1 % pothole area = 7 m2 of ellipse = 7 / (pi/4) m2 of patch
    c = pav.future_cost(sim([3.0], [1.0]), 0, "12", 700.0, costs, cfg)
    assert c[0] == pytest.approx(7.0 / (np.pi / 4) * 334.3)


def test_needed_cost_rules(cfg: Config) -> None:
    costs = pav.segment_costs(700.0, cfg)
    s = SimResult(labels=["0", "6"])
    s.rating["6"] = np.array([[3.0], [2.0], [1.0]])
    s.potholes["0"] = np.array([[0.2], [0.2], [0.2]])
    s.potholes["6"] = np.array([[0.2], [0.4], [5.0]])
    seal = 14_000.0
    n = pav.needed_cost("CRACK_SEAL", s, 0, "6", seal, costs)
    assert list(n) == [seal, costs.renewal, costs.renewal]
    n = pav.needed_cost("RENEWAL_BC_30_40", s, 0, "6", costs.renewal, costs)
    assert list(n) == [costs.renewal, costs.renewal, costs.strengthen]
    assert (
        list(pav.needed_cost("INVESTIGATE_STRENGTHEN", s, 0, "6", costs.strengthen, costs))
        == [costs.strengthen] * 3
    )
    n = pav.needed_cost("POTHOLE_PATCH", s, 0, "6", 1000.0, costs)
    assert list(n) == [1000.0, 2000.0, 5000.0]  # growth ratio 1, 2 and capped at 5


def test_trigger_month() -> None:
    s = SimResult(labels=[str(m) for m in pav.MONTHS])
    for m in pav.MONTHS:
        s.rating[str(m)] = np.array([[3.0], [3.0]]) if m < 7 else np.array([[1.9], [3.0]])
    assert pav.trigger_month(s, 0, 0.5) == 7  # half of the draws have reached 2.0 from month 7
    assert pav.trigger_month(s, 0, 0.6) is None
    s2 = SimResult(labels=[str(m) for m in pav.MONTHS])
    for m in pav.MONTHS:
        s2.rating[str(m)] = np.array([[1.5]])
    assert pav.trigger_month(s2, 0, 0.5) == 0  # already there


# =============================== candidate generation (synthetic) ==============================
ASOF = date(2026, 10, 2)


def frames(
    cfg: Config,
    segs: list[dict[str, float]],
    findings: list[dict[str, Any]] | None = None,
    requirements: list[dict[str, Any]] | None = None,
    features: list[dict[str, Any]] | None = None,
    observations: list[dict[str, Any]] | None = None,
    blocked: tuple[str, ...] = (),
    seed: int = 3,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    sg: list[dict[str, Any]] = []
    dr: list[dict[str, Any]] = []
    for i, s in enumerate(segs):
        sid = f"seg_{i * 100:05d}"
        q = {k: s.get(k, 0.0) for k in ("cracking", "ravelling", "potholes", "patching")}
        r = rate_segment(q, cfg)
        rows.append(
            {
                "segment_id": sid,
                "cracking_pct": q["cracking"],
                "ravelling_pct": q["ravelling"],
                "potholes_pct": q["potholes"],
                "patching_pct": q["patching"],
                "rating_irc_norm": r.norm,
            }
        )
        sg.append(
            {
                "segment_id": sid,
                "ch_start_m": i * 100.0,
                "ch_end_m": i * 100.0 + 100.0,
                "area_m2": 700.0,
            }
        )
        for side in ("L", "R"):
            blk = sid in blocked and side == "L"
            dr.append(
                {
                    "segment_id": sid,
                    "side": side,
                    "state": "drain_blocked" if blk else "drain_clear",
                    "confidence": 1.0,
                    "n_images": 10,
                    "df_hdm4": 3.5 if blk else 1.5,
                }
            )
    f_cols = [
        "finding_id",
        "req_id",
        "obs_id",
        "rule_id",
        "asset_type",
        "finding_type",
        "criticality",
        "chainage_m",
        "citation",
    ]
    r_cols = ["req_id", "feature_id", "window_start_m", "window_end_m", "expected_count"]
    o_cols = ["class_name", "chainage_m", "extent_m2", "along_m", "kind", "obs_id"]
    ft_cols = ["feature_id", "type", "ch_start_m", "ch_end_m", "attrs"]
    d_cols = [
        "segment_id",
        "cracking_pct",
        "ravelling_pct",
        "potholes_pct",
        "patching_pct",
        "rating_irc_norm",
    ]
    s_cols = ["segment_id", "ch_start_m", "ch_end_m", "area_m2"]
    dr_cols = ["segment_id", "side", "state", "confidence", "n_images", "df_hdm4"]
    return build_interventions(
        pd.DataFrame(rows, columns=d_cols),
        pd.DataFrame(dr, columns=dr_cols),
        pd.DataFrame(sg, columns=s_cols),
        pd.DataFrame(observations or [], columns=o_cols),
        pd.DataFrame(findings or [], columns=f_cols),
        pd.DataFrame(requirements or [], columns=r_cols),
        pd.DataFrame(features or [], columns=ft_cols),
        pd.DataFrame({"highway_class": ["primary"]}),
        cfg,
        ASOF,
        seed,
    )


CLEAN = {}
FAIR = {"cracking": 9.0, "ravelling": 8.0, "potholes": 0.5, "patching": 8.0}
POOR = {"cracking": 15.0, "ravelling": 12.0, "potholes": 2.0, "patching": 12.0}


def codes(df: pd.DataFrame, target: str) -> set[str]:
    return set(df[df["target_id"] == target]["treatment_code"])


def test_applicability_by_rating(cfg: Config) -> None:
    iv = frames(cfg, [{"cracking": 3.0, "ravelling": 0.5}, FAIR, POOR, CLEAN])
    good, fair, poor, clean = (f"seg_{i * 100:05d}" for i in range(4))
    assert codes(iv, good) <= {"CRACK_SEAL", "MICRO_SURF"} and "RENEWAL_BC_30_40" not in codes(
        iv, good
    )
    assert "RENEWAL_BC_30_40" in codes(iv, fair) and not {"CRACK_SEAL", "MICRO_SURF"} & codes(
        iv, fair
    )
    assert "INVESTIGATE_STRENGTHEN" not in codes(iv, fair)
    assert {"RENEWAL_BC_30_40", "INVESTIGATE_STRENGTHEN"} <= codes(iv, poor)
    assert codes(iv, clean) == set()  # nothing to treat
    assert "EDGE_REPAIR" not in set(iv["treatment_code"])


def test_pavement_group_and_quantities(cfg: Config) -> None:
    iv = frames(cfg, [POOR, FAIR])
    pav_items = iv[
        iv["treatment_code"].isin(["RENEWAL_BC_30_40", "INVESTIGATE_STRENGTHEN", "POTHOLE_PATCH"])
    ]
    for sid, g in pav_items.groupby("target_id"):
        assert set(g["group_id"]) == {f"pav_{sid}"}
    assert set(iv[iv["target_id"] == "seg_00000"]["group_id"]) == {"pav_seg_00000"}
    assert iv["group_id"].dropna().nunique() == 2
    r = iv[iv["treatment_code"] == "RENEWAL_BC_30_40"].iloc[0]
    assert r["qty"] == 700 and r["unit"] == "m2" and r["cost_inr"] == pytest.approx(700 * 338.54)
    assert (
        iv["cost_inr"]
        .eq(
            iv["qty"]
            * iv["treatment_code"].map(
                {
                    t.code: cfg.costs.items[t.cost_item].rate_inr.value
                    for t in cfg.treatments.treatments
                }
            )
        )
        .all()
    )


def test_failed_segment_benefits(cfg: Config) -> None:
    iv = frames(cfg, [POOR, FAIR]).set_index(["target_id", "treatment_code"])
    ren_poor = iv.loc[("seg_00000", "RENEWAL_BC_30_40")]
    inv_poor = iv.loc[("seg_00000", "INVESTIGATE_STRENGTHEN")]
    # an untreated Poor segment will need strengthening, so renewing now avoids more than it costs
    assert ren_poor["benefit_pav_inr"] > ren_poor["cost_inr"]
    assert inv_poor["benefit_pav_inr"] == pytest.approx(ren_poor["benefit_pav_inr"], rel=0.05)
    assert inv_poor["cost_inr"] > ren_poor["cost_inr"]  # same effect, higher price
    ren_fair = iv.loc[("seg_00100", "RENEWAL_BC_30_40")]
    assert ren_fair["cost_inr"] <= ren_fair["benefit_pav_inr"] < 2.0 * ren_fair["cost_inr"]
    assert ren_poor["rating_now"] == 1.0 and ren_fair["rating_now"] == pytest.approx(1.4, abs=0.2)
    for col in ("benefit_pav", "delay_cost_3m", "delay_cost_6m", "delay_cost_12m"):
        lo, hi = (
            (f"{col}_lo", f"{col}_hi")
            if col.startswith("delay")
            else ("benefit_pav_lo", "benefit_pav_hi")
        )
        assert (iv[lo] <= iv[col if col.startswith("delay") else "benefit_pav_inr"] + 1e-6).all()
        assert (iv[hi] >= iv[col if col.startswith("delay") else "benefit_pav_inr"] - 1e-6).all()


def test_cost_of_waiting_grows_with_the_delay(cfg: Config) -> None:
    iv = frames(
        cfg, [{"cracking": 4.8, "ravelling": 0.9, "potholes": 0.09, "patching": 0.9}, FAIR, POOR]
    )
    for r in iv.itertuples():
        assert 0.0 <= r.delay_cost_3m <= r.delay_cost_6m + 1e-6 <= r.delay_cost_12m + 1e-6
    seal = iv[iv["treatment_code"] == "CRACK_SEAL"].iloc[0]
    assert seal["delay_cost_12m"] > 0
    inv = iv[iv["treatment_code"] == "INVESTIGATE_STRENGTHEN"].iloc[0]
    assert inv["delay_cost_12m"] == 0.0  # nothing heavier exists to escalate to


def test_trigger_month_and_rationale(cfg: Config) -> None:
    iv = frames(cfg, [POOR, FAIR, {"cracking": 2.0}])
    poor = iv[(iv["target_id"] == "seg_00000") & (iv["treatment_code"] == "RENEWAL_BC_30_40")].iloc[
        0
    ]
    assert poor["trigger_month"] == 0
    good = iv[iv["target_id"] == "seg_00200"]
    assert good["trigger_month"].isna().all()
    assert "Rating 1.0" in poor["rationale"] and "IRC:82-2015" in " ".join(poor["citations"])


def test_potholes_are_must_do_above_the_policy_threshold(cfg: Config) -> None:
    obs = [
        {
            "class_name": "pothole",
            "chainage_m": 10.0,
            "extent_m2": 0.2,
            "along_m": 0.6,
            "kind": "distress",
            "obs_id": "o1",
        },
        {
            "class_name": "pothole",
            "chainage_m": 20.0,
            "extent_m2": np.nan,
            "along_m": np.nan,
            "kind": "distress",
            "obs_id": "o2",
        },
    ]
    iv = frames(cfg, [{"potholes": 1.5, "cracking": 1.0}, {"potholes": 0.2}], observations=obs)
    patches = iv[iv["treatment_code"] == "POTHOLE_PATCH"].set_index("target_id")
    assert bool(patches.loc["seg_00000", "must_do"]) and not bool(
        patches.loc["seg_00100", "must_do"]
    )
    # one measurable pothole (bounding box 0.2 / (pi/4)) plus one existence-only pothole (default box)
    assert patches.loc["seg_00000", "qty"] == pytest.approx(0.2 / (np.pi / 4) + 0.36)


def test_blocked_drain_candidate(cfg: Config) -> None:
    iv = frames(cfg, [{"cracking": 6.0}, CLEAN], blocked=("seg_00000",))
    d = iv[iv["treatment_code"] == "DRAIN_CLEAR"]
    assert (
        list(d["target_id"]) == ["seg_00000"]
        and d["qty"].iloc[0] == 100.0
        and d["unit"].iloc[0] == "m"
    )
    assert d["group_id"].isna().all() and d["benefit_pav_inr"].iloc[0] > 0
    assert d["trigger_month"].isna().all()


def test_asset_findings_become_works(cfg: Config) -> None:
    feats = [
        {
            "feature_id": "curve_1",
            "type": "curve",
            "ch_start_m": 400.0,
            "ch_end_m": 520.0,
            "attrs": json.dumps({"warrants_curve_sign": True}),
        },
        {
            "feature_id": "bridge_1",
            "type": "bridge",
            "ch_start_m": 700.0,
            "ch_end_m": 750.0,
            "attrs": "{}",
        },
    ]
    reqs = [
        {
            "req_id": "r1",
            "feature_id": "curve_1",
            "window_start_m": 155.0,
            "window_end_m": 220.0,
            "expected_count": pd.NA,
        },
        {
            "req_id": "r2",
            "feature_id": "curve_1",
            "window_start_m": 350.0,
            "window_end_m": 520.0,
            "expected_count": 6,
        },
        {
            "req_id": "r3",
            "feature_id": "bridge_1",
            "window_start_m": 675.0,
            "window_end_m": 700.0,
            "expected_count": pd.NA,
        },
    ]

    def f(
        i: int,
        req: str | None,
        rule: str | None,
        asset: str,
        ftype: str,
        crit: str | None,
        ch: float,
    ) -> dict[str, Any]:
        return {
            "finding_id": f"f{i}",
            "req_id": req,
            "obs_id": None,
            "rule_id": rule,
            "asset_type": asset,
            "finding_type": ftype,
            "criticality": crit,
            "chainage_m": ch,
            "citation": "IRC test",
        }

    findings = [
        f(1, "r1", "CURVE_WARNING_SIGN", "traffic_sign", "missing", "critical", 187.5),
        f(2, "r2", "CHEVRONS", "traffic_sign", "missing", "major", 435.0),
        f(3, "r3", "BARRIER_BRIDGE_APPROACH", "crash_barrier", "damaged", "advisory", 690.0),
        f(4, None, None, "traffic_sign", "faded", None, 900.0),
        f(5, "r1", "CURVE_WARNING_SIGN", "traffic_sign", "present_ok", "critical", 190.0),
        f(6, None, None, "traffic_sign", "obscured", None, 950.0),
        f(7, "r1", "CURVE_WARNING_SIGN", "traffic_sign", "not_assessable", "critical", 190.0),
    ]
    iv = frames(cfg, [CLEAN], findings=findings, requirements=reqs, features=feats).set_index(
        "target_id"
    )
    assert set(iv.index) == {
        "f1",
        "f2",
        "f3",
        "f4",
    }  # present_ok, obscured and not_assessable generate nothing
    assert iv.loc["f1", "treatment_code"] == "SIGN_INSTALL" and bool(iv.loc["f1", "must_do"])
    assert (
        iv.loc["f2", "treatment_code"] == "CHEVRON_SET"
        and iv.loc["f2", "qty"] == 6
        and not bool(iv.loc["f2", "must_do"])
    )
    assert iv.loc["f3", "treatment_code"] == "BARRIER_REPAIR" and iv.loc["f3", "qty"] == 25.0
    assert iv.loc["f4", "treatment_code"] == "SIGN_REPLACE"
    assert (iv["benefit_pav_inr"] == 0).all() and (iv["benefit_safety_inr"] > 0).all()
    assert iv["group_id"].isna().all() and iv["rating_now"].isna().all()
    # curve 1 warrants a sign: multiplier 2.0 over its 120 m extent
    assert iv.loc["f1", "benefit_safety_inr"] == pytest.approx(
        1.41 * 0.120 * 2.0 * 0.22 * 7_809_061.75
    )
    # the replacement of a faded sign recovers half of the effect, on the baseline 100 m exposure
    assert iv.loc["f4", "benefit_safety_inr"] == pytest.approx(
        1.41 * 0.1 * 1.0 * 0.05 * 7_809_061.75 * 0.5
    )
    assert iv.loc["f1", "delay_cost_12m"] == pytest.approx(iv.loc["f1", "benefit_safety_inr"])
    assert iv.loc["f1", "delay_cost_3m"] == pytest.approx(iv.loc["f1", "benefit_safety_inr"] / 4)


def test_renewal_supersedes_marking_repaint(cfg: Config) -> None:
    findings = [
        {
            "finding_id": "m1",
            "req_id": None,
            "obs_id": "o9",
            "rule_id": None,
            "asset_type": "marking",
            "finding_type": "faded",
            "criticality": None,
            "chainage_m": 50.0,
            "citation": None,
        }
    ]
    obs = [
        {
            "class_name": "marking_faded",
            "chainage_m": 50.0,
            "extent_m2": 0.3,
            "along_m": 2.0,
            "kind": "asset",
            "obs_id": "o9",
        }
    ]
    iv = frames(cfg, [POOR, FAIR], findings=findings, observations=obs).set_index(
        ["target_id", "treatment_code"]
    )
    repaint = iv.loc[("m1", "MARKING_REPAINT")]
    renewal = iv.loc[("seg_00000", "RENEWAL_BC_30_40")]
    invest = iv.loc[("seg_00000", "INVESTIGATE_STRENGTHEN")]
    assert list(repaint["conflicts_with"]) == sorted([renewal["iv_id"], invest["iv_id"]])
    assert list(renewal["conflicts_with"]) == [repaint["iv_id"]]
    assert renewal["benefit_safety_inr"] == pytest.approx(
        repaint["benefit_safety_inr"]
    )  # renewal is credited
    other = iv.loc[("seg_00100", "RENEWAL_BC_30_40")]
    assert len(other["conflicts_with"]) == 0 and other["benefit_safety_inr"] == 0
    assert repaint["qty"] == 2.0  # one faded marking of 2 m


def test_every_item_can_be_selected_or_is_must_do(cfg: Config) -> None:
    iv = frames(cfg, [POOR, FAIR, {"cracking": 6.0, "ravelling": 2.0}])
    useful = (iv["benefit_pav_inr"] > 0) | (iv["benefit_safety_inr"] > 0) | iv["must_do"]
    assert useful.all()
    assert iv["iv_id"].is_unique and iv["iv_id"].tolist() == sorted(iv["iv_id"])


def test_no_segments_and_no_findings(cfg: Config) -> None:
    iv = frames(cfg, [])
    assert len(iv) == 0


def test_deterministic_for_a_seed(cfg: Config) -> None:
    a = frames(cfg, [POOR, FAIR, {"cracking": 6.0}], seed=11)
    b = frames(cfg, [POOR, FAIR, {"cracking": 6.0}], seed=11)
    c = frames(cfg, [POOR, FAIR, {"cracking": 6.0}], seed=12)
    pd.testing.assert_frame_equal(a, b)
    assert not a["benefit_pav_inr"].equals(c["benefit_pav_inr"]) or len(a) == 0


# =============================== config checks =================================================
def test_config_rejects_unit_mismatch_and_unknown_cmf(tmp_path: Path) -> None:
    dst = tmp_path / "c"
    shutil.copytree(default_config_dir(), dst)
    t = yaml.safe_load((dst / "treatments.yaml").read_text())
    t["treatments"][0]["unit"] = "m"  # CRACK_SEAL is priced per m2
    (dst / "treatments.yaml").write_text(yaml.safe_dump(t))
    with pytest.raises(ConfigError, match="unit"):
        load_config(dst)
    shutil.copy(default_config_dir() / "treatments.yaml", dst / "treatments.yaml")
    s = yaml.safe_load((dst / "safety.yaml").read_text())
    s["cmf_key"]["CHEVRONS"] = "nonexistent"
    (dst / "safety.yaml").write_text(yaml.safe_dump(s))
    with pytest.raises(ConfigError, match="CMF"):
        load_config(dst)


# =============================== fixture integration ===========================================
@pytest.fixture(scope="module")
def run(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    m = RunManager(tmp_path_factory.mktemp("data"), build_registry(), cfg, "synthetic")
    m.execute()
    return m.run_dir


def test_fixture_interventions(run: Path, cfg: Config) -> None:
    iv = read_artefact("interventions", run / "S14_interventions")
    counts = iv["treatment_code"].value_counts().to_dict()
    assert (
        counts["SIGN_INSTALL"] == 3 and counts["CHEVRON_SET"] == 2 and counts["DELINEATOR_SET"] == 4
    )
    assert (
        counts["SIGN_REPLACE"] == 1
        and counts["BARRIER_REPAIR"] == 1
        and counts["MARKING_REPAINT"] == 2
    )
    assert counts["DRAIN_CLEAR"] == 3 and counts["POTHOLE_PATCH"] == 1
    assert "RENEWAL_BC_30_40" not in counts  # every fixture segment is Good
    assert set(iv[iv["treatment_code"] == "DRAIN_CLEAR"]["target_id"]) == {
        "seg_00500",
        "seg_00800",
        "seg_01600",
    }
    assert not (
        iv["target_id"] == "seg_01100"
    ).any()  # the unassessable segment gets no pavement works
    must = iv[iv["must_do"]]
    assert list(must["treatment_code"]) == ["SIGN_INSTALL"]  # the missing curve-2 warning sign
    chev = iv[iv["treatment_code"] == "CHEVRON_SET"]
    assert sorted(chev["qty"]) == [5.0, 6.0]
    patch = iv[iv["treatment_code"] == "POTHOLE_PATCH"].iloc[0]
    assert patch["target_id"] == "seg_00200" and patch["qty"] == pytest.approx(5 * 0.6 * 0.5)
    assert (
        iv["cost_inr"].gt(0).all()
        and (iv["benefit_pav_inr"] + iv["benefit_safety_inr"]).gt(0).all()
    )


def test_fixture_stage_is_cached(cfg: Config, run: Path) -> None:
    again = RunManager(
        run.parent.parent, build_registry(), cfg, "synthetic", run_id=run.name
    ).execute()
    assert again.ran == []
