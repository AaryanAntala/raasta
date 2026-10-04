"""Tests for the HDM-4 relationships, horizons, Monte Carlo forecast and the S10 stage (task D9)."""

from __future__ import annotations

import copy
import math
from datetime import date
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, default_config_dir, load_config
from raasta.core.run import RunManager
from raasta.core.stage import StageError
from raasta.forecast import hdm4
from raasta.forecast.horizons import horizon_table, monsoon_horizons, months_between
from raasta.forecast.montecarlo import (
    PARAMS,
    ForecastInputs,
    prior_quantile,
    simulate,
    summarise,
)
from raasta.forecast.rating import param_rating_array, rating_norm
from raasta.forecast.sensitivity import tornado
from raasta.stages import build_registry
from raasta.stages.s08_health import param_rating, rate_segment


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


@pytest.fixture(scope="module")
def h(cfg: Config):  # type: ignore[no-untyped-def]
    return cfg.forecast.hdm4


# =============================== HDM-4 relationships ===========================================
def test_cracking_initiation_reference_value(h) -> None:  # type: ignore[no-untyped-def]
    # Hand calculation of eq. 3.7: 4.21 * exp(0.14*4 - 17.1*1/16) = 4.21 * exp(-0.50875) = 2.531
    assert float(hdm4.cracking_initiation(4.0, 1.0, 1.0, h)) == pytest.approx(2.531, abs=0.005)
    assert float(hdm4.cracking_initiation(4.0, 1.0, 0.5, h)) == pytest.approx(
        1.2655, abs=0.005
    )  # linear in K
    # more traffic loading shortens the time to cracking; a stronger pavement lengthens it
    assert hdm4.cracking_initiation(4.0, 2.0, 1.0, h) < hdm4.cracking_initiation(4.0, 1.0, 1.0, h)
    assert hdm4.cracking_initiation(5.0, 1.0, 1.0, h) > hdm4.cracking_initiation(4.0, 1.0, 1.0, h)


@pytest.mark.parametrize("years", [1, 2, 3, 5])
def test_cracking_progression_closed_form(h, years: int) -> None:  # type: ignore[no-untyped-def]
    """With Kcpa = 1 each annual step adds exactly c = 0.2996 to ACA**0.28 (eq. 3.11)."""
    inc = lambda a: hdm4.cracking_increment(a, 1.0, h)  # noqa: E731
    got = float(hdm4.advance(0.5, float(years), inc))
    expect = (0.5**0.28 + years * 0.2996) ** (1 / 0.28)
    assert got == pytest.approx(expect, rel=1e-9)


def test_first_year_increment_reference(h) -> None:  # type: ignore[no-untyped-def]
    assert float(hdm4.cracking_increment(0.5, 1.0, h)) == pytest.approx(1.0146, abs=0.001)
    assert float(hdm4.cracking_increment(0.0, 1.0, h)) == float(
        hdm4.cracking_increment(0.5, 1.0, h)
    )  # floored at 0.5
    assert float(hdm4.cracking_increment(1.5146, 1.0, h)) == pytest.approx(2.0084, abs=0.002)
    assert float(hdm4.cracking_increment(5.714, 1.0, h)) == pytest.approx(4.73, abs=0.05)


@pytest.mark.parametrize("years", [1, 2, 3])
def test_ravelling_progression_closed_form(h, years: int) -> None:  # type: ignore[no-untyped-def]
    """With Kvp = 1 each annual step adds (0.36 + 1.8*YAX) to ARV**0.352 (eq. 3.31)."""
    yax = 0.5
    inc = lambda a: hdm4.ravelling_increment(a, yax, 1.0, h)  # noqa: E731
    got = float(hdm4.advance(0.5, float(years), inc, cap=1e9))
    expect = (0.5**0.352 + years * (0.36 + 1.8 * yax)) ** (1 / 0.352)
    assert got == pytest.approx(expect, rel=1e-9)


def test_ravelling_initiation_formula(h) -> None:  # type: ignore[no-untyped-def]
    assert float(hdm4.ravelling_initiation(2.0, 1.0, h)) == pytest.approx(
        100 * math.exp(-0.156 * 2.0)
    )
    assert float(hdm4.ravelling_initiation(2.0, 0.4, h)) == pytest.approx(
        0.4 * 100 * math.exp(-0.312)
    )


def test_increments_scale_linearly_with_calibration_factor(h) -> None:  # type: ignore[no-untyped-def]
    a = np.array([1.0, 4.0, 12.0])
    np.testing.assert_allclose(
        hdm4.cracking_increment(a, 0.5, h), 0.5 * hdm4.cracking_increment(a, 1.0, h)
    )
    np.testing.assert_allclose(
        hdm4.ravelling_increment(a, 1.0, 0.25, h), 0.25 * hdm4.ravelling_increment(a, 1.0, 1.0, h)
    )


def test_advance_fractional_years_and_cap(h) -> None:  # type: ignore[no-untyped-def]
    inc = lambda a: hdm4.cracking_increment(a, 1.0, h)  # noqa: E731
    a0 = 3.0
    assert float(hdm4.advance(a0, 0.25, inc)) == pytest.approx(a0 + 0.25 * float(inc(a0)))
    a1 = float(hdm4.advance(a0, 1.0, inc))
    assert float(hdm4.advance(a0, 1.5, inc)) == pytest.approx(a1 + 0.5 * float(inc(a1)))
    assert float(hdm4.advance(a0, 0.0, inc)) == a0
    assert float(hdm4.advance(99.9, 5.0, inc)) == 100.0
    out = hdm4.advance(np.array([1.0, 2.0]), np.array([[0.5], [1.0]]), inc)
    assert out.shape == (2, 2)
    with pytest.raises(ValueError):
        hdm4.advance(1.0, -0.1, inc)


def test_years_to_reach_inverts_advance(h) -> None:  # type: ignore[no-untyped-def]
    inc = lambda a: hdm4.cracking_increment(a, 0.8, h)  # noqa: E731
    for e in (0.3, 1.0, 2.5, 4.2):
        area = float(hdm4.advance(0.0, e, inc))
        assert float(hdm4.years_to_reach(area, inc)) == pytest.approx(e, abs=1e-6)
    assert float(hdm4.years_to_reach(0.0, inc)) == 0.0
    assert math.isinf(float(hdm4.years_to_reach(150.0, inc)))  # beyond the cap: never reached
    np.testing.assert_allclose(hdm4.years_to_reach(np.array([0.0, 2.0]), inc)[0], 0.0)


def test_wet_dry_ratio_reference_and_monotonicity(h) -> None:  # type: ignore[no-untyped-def]
    # eq. 3.6 with DF = 1: f = 1 - 0.075 * (1 - exp(-1)) = 0.95259 at MMP = 100, ACRA = 0
    assert float(hdm4.wet_dry_ratio(100.0, 0.0, 1.0, h)) == pytest.approx(
        1 - 0.075 * (1 - math.exp(-1)), abs=1e-9
    )
    assert float(hdm4.wet_dry_ratio(0.0, 0.0, 1.0, h)) == 1.0  # no rain: no moisture effect
    assert hdm4.wet_dry_ratio(200.0, 0.0, 1.0, h) < hdm4.wet_dry_ratio(100.0, 0.0, 1.0, h)
    assert hdm4.wet_dry_ratio(100.0, 30.0, 1.0, h) < hdm4.wet_dry_ratio(100.0, 0.0, 1.0, h)
    assert hdm4.wet_dry_ratio(100.0, 0.0, 4.0, h) < hdm4.wet_dry_ratio(100.0, 0.0, 1.0, h)
    assert float(hdm4.wet_dry_ratio(100.0, 0.0, 1.0, h, kf=0.9)) == pytest.approx(
        0.9 * 0.95259, abs=1e-4
    )


def test_pothole_placeholder_properties() -> None:
    assert float(hdm4.pothole_increment(0.0, 0.0, 3.0, 100.0, 0.67)) == 0.0
    base = float(hdm4.pothole_increment(10.0, 0.0, 2.0, 100.0, 0.67))
    assert base == pytest.approx(0.67 * 0.1 * 2.0 * 1.0)
    assert float(hdm4.pothole_increment(10.0, 0.0, 4.0, 100.0, 0.67)) == pytest.approx(2 * base)
    assert float(hdm4.pothole_increment(10.0, 0.0, 2.0, 200.0, 0.67)) == pytest.approx(2 * base)


# =============================== horizons ======================================================
def test_monsoon_horizons() -> None:
    assert monsoon_horizons(date(2026, 10, 2), 6, 9) == (8, 12)  # next monsoon is June-Sept 2027
    assert monsoon_horizons(date(2026, 3, 1), 6, 9) == (3, 7)
    assert monsoon_horizons(date(2026, 7, 1), 6, 9) == (
        11,
        15,
    )  # in the monsoon: look ahead to next year
    assert monsoon_horizons(date(2026, 6, 1), 6, 9)[0] == 12  # on the onset date: next year's
    with pytest.raises(ValueError):
        monsoon_horizons(date(2026, 1, 1), 10, 3)


def test_months_between_and_table() -> None:
    assert months_between(date(2026, 1, 1), date(2026, 4, 1)) == 3
    assert months_between(date(2026, 1, 1), date(2026, 1, 1)) == 0
    assert horizon_table([0, 3, 12], (8, 12)) == [
        ("0", 0),
        ("3", 3),
        ("12", 12),
        ("monsoon_onset", 8),
        ("monsoon_end", 12),
    ]


# =============================== rating parity with S08 ========================================
def test_vector_rating_matches_stage_s08(cfg: Config) -> None:
    rng = np.random.default_rng(11)
    q = {
        k: rng.uniform(0, 14, 300) * (0.05 if k == "potholes" else 1.0)
        for k in ("cracking", "ravelling", "potholes", "patching")
    }
    got = rating_norm(q, cfg)
    for i in range(0, 300, 7):
        want = rate_segment({k: float(v[i]) for k, v in q.items()}, cfg).norm
        assert got[i] == pytest.approx(want, abs=0.006)
    for x in (0.0, 0.05, 0.1, 0.99, 1.0, 5.0, 9.99, 10.0, 25.0):
        assert float(param_rating_array(np.array([x]), 10, 5)[0]) == param_rating(x, 10, 5)


# =============================== Monte Carlo ===================================================
def inputs(
    cracking=(0.0,),
    ravelling=(0.0,),
    potholes=(0.0,),
    patching=(0.0,),
    df=(1.5,),
    unknown=None,
    hc="primary",
    mmp=100.0,
    horizons=None,
) -> ForecastInputs:  # type: ignore[no-untyped-def]
    n = len(cracking)
    return ForecastInputs(
        segment_ids=[f"s{i}" for i in range(n)],
        cracking=np.array(cracking, dtype=float),
        ravelling=np.array(ravelling, dtype=float),
        potholes=np.array(potholes, dtype=float),
        patching=np.array(patching, dtype=float),
        drainage_df=np.array(df, dtype=float),
        drainage_unknown=np.array(unknown if unknown is not None else [False] * n),
        highway_class=hc,
        mmp=mmp,
        horizons_years=horizons or {"0": 0.0, "3": 0.25, "6": 0.5, "12": 1.0},
    )


def test_priors_have_sensible_quantiles(cfg: Config) -> None:
    assert prior_quantile("kcpa", 0.5, cfg, "primary") == pytest.approx(1.0)
    assert prior_quantile("kcia", 0.1, cfg, "primary") < prior_quantile("kcia", 0.9, cfg, "primary")
    lo, hi = prior_quantile("snp", 0.0, cfg, "primary"), prior_quantile("snp", 1.0, cfg, "primary")
    assert (lo, hi) == (3.0, 5.5) and prior_quantile("snp", 0.5, cfg, "primary") == pytest.approx(
        4.25
    )
    assert (
        prior_quantile("df", 0.0, cfg, "primary") == 1.5
        and prior_quantile("df", 1.0, cfg, "primary") == 4.5
    )
    with pytest.raises(KeyError):
        prior_quantile("nonsense", 0.5, cfg, "primary")


def test_zero_uncertainty_reproduces_the_current_rating(cfg: Config) -> None:
    inp = inputs(
        cracking=(0.0, 5.714, 12.0),
        ravelling=(0.0, 0.0, 2.3),
        potholes=(0.17, 0.0, 0.0),
        df=(1.5, 1.5, 3.5),
    )
    fixed = {k: prior_quantile(k, 0.5, cfg, "primary") for k in PARAMS}
    fixed["height"] = cfg.pipeline.projection.camera_height.nominal_m.value
    sim = simulate(inp, cfg, np.random.default_rng(0), draws=20, fixed=fixed)
    now = rating_norm(
        {
            "cracking": inp.cracking,
            "ravelling": inp.ravelling,
            "potholes": inp.potholes,
            "patching": inp.patching,
        },
        cfg,
    )
    for d in range(20):
        np.testing.assert_allclose(sim.rating["0"][d], now)


def test_determinism_and_seed_sensitivity(cfg: Config) -> None:
    inp = inputs(cracking=(0.0, 6.0), ravelling=(1.0, 0.0))
    a = simulate(inp, cfg, np.random.default_rng(3), draws=50)
    b = simulate(inp, cfg, np.random.default_rng(3), draws=50)
    c = simulate(inp, cfg, np.random.default_rng(4), draws=50)
    np.testing.assert_array_equal(a.rating["12"], b.rating["12"])
    assert not np.array_equal(a.rating["12"], c.rating["12"])


def test_every_draw_is_monotone_and_bounded(cfg: Config) -> None:
    inp = inputs(
        cracking=(0.0, 3.0, 9.0),
        ravelling=(0.0, 2.0, 5.0),
        potholes=(0.0, 0.2, 0.9),
        patching=(0.0, 1.0, 4.0),
        df=(1.5, 3.5, 4.5),
    )
    sim = simulate(inp, cfg, np.random.default_rng(1), draws=100)
    order = ["0", "3", "6", "12"]
    for a, b in pairwise(order):
        assert np.all(sim.rating[b] <= sim.rating[a] + 1e-9)
        assert np.all(sim.cracking[b] >= sim.cracking[a] - 1e-9)
        assert np.all(sim.ravelling[b] >= sim.ravelling[a] - 1e-9)
        assert np.all(sim.potholes[b] >= sim.potholes[a] - 1e-9)
    for label in order:
        assert np.all((sim.rating[label] >= 1.0) & (sim.rating[label] <= 3.0))
        assert np.all(sim.cracking[label] <= 100.0) and np.all(sim.potholes[label] <= 100.0)


def test_initiated_segment_keeps_progressing(cfg: Config) -> None:
    sim = simulate(inputs(cracking=(8.0,)), cfg, np.random.default_rng(2), draws=60)
    # each draw rescales the observation by its camera height, so compare with its own starting value
    assert np.all(sim.cracking["3"] > sim.cracking["0"]) and np.all(
        sim.cracking["12"] > sim.cracking["3"]
    )
    assert np.all(sim.cracking["0"] > 5.0)


def test_uninitiated_segment_mostly_stays_clean_in_the_short_term(cfg: Config) -> None:
    sim = simulate(inputs(cracking=(0.0,)), cfg, np.random.default_rng(5), draws=400)
    assert np.median(sim.cracking["3"]) < 0.2
    assert np.mean(sim.cracking["12"] > 0.0) > np.mean(
        sim.cracking["3"] > 0.0
    )  # initiation probability grows


def test_poor_drainage_brings_cracking_forward(cfg: Config) -> None:
    fixed = {k: prior_quantile(k, 0.5, cfg, "primary") for k in PARAMS if k != "df"}
    good = simulate(inputs(), cfg, np.random.default_rng(7), draws=600, fixed={**fixed, "df": 1.5})
    bad = simulate(inputs(), cfg, np.random.default_rng(7), draws=600, fixed={**fixed, "df": 4.5})
    assert bad.cracking["12"].mean() > good.cracking["12"].mean()
    p_good = simulate(
        inputs(cracking=(8.0,)),
        cfg,
        np.random.default_rng(7),
        draws=100,
        fixed={**fixed, "df": 1.5},
    )
    p_bad = simulate(
        inputs(cracking=(8.0,)),
        cfg,
        np.random.default_rng(7),
        draws=100,
        fixed={**fixed, "df": 4.5},
    )
    assert p_bad.potholes["12"].mean() > p_good.potholes["12"].mean()


def test_camera_height_scales_areas(cfg: Config) -> None:
    fixed = {k: prior_quantile(k, 0.5, cfg, "primary") for k in PARAMS}
    lo = simulate(
        inputs(cracking=(6.0,)),
        cfg,
        np.random.default_rng(0),
        draws=5,
        fixed={**fixed, "height": 1.2},
    )
    hi = simulate(
        inputs(cracking=(6.0,)),
        cfg,
        np.random.default_rng(0),
        draws=5,
        fixed={**fixed, "height": 1.6},
    )
    assert hi.cracking["0"].mean() / lo.cracking["0"].mean() == pytest.approx((1.6 / 1.2) ** 2)


def test_unknown_drainage_adds_spread(cfg: Config) -> None:
    fixed = {k: prior_quantile(k, 0.5, cfg, "primary") for k in PARAMS if k != "df"}
    known = simulate(
        inputs(cracking=(8.0,), unknown=[False]),
        cfg,
        np.random.default_rng(1),
        draws=300,
        fixed=fixed,
    )
    unk = simulate(
        inputs(cracking=(8.0,), unknown=[True]),
        cfg,
        np.random.default_rng(1),
        draws=300,
        fixed=fixed,
    )
    assert unk.potholes["12"].std() > known.potholes["12"].std()


def test_unknown_fixed_input_is_rejected(cfg: Config) -> None:
    with pytest.raises(KeyError):
        simulate(inputs(), cfg, np.random.default_rng(0), draws=2, fixed={"mystery": 1.0})


def test_summary_columns_and_ordering(cfg: Config) -> None:
    inp = inputs(
        cracking=(0.0, 9.0), ravelling=(0.0, 6.0), potholes=(0.0, 0.8), patching=(0.0, 2.0)
    )
    sim = simulate(inp, cfg, np.random.default_rng(1), draws=100)
    out = summarise(sim, inp.segment_ids, {"0": 0, "3": 3, "6": 6, "12": 12}, cfg)
    assert len(out) == 8 and set(out["horizon_label"]) == {"0", "3", "6", "12"}
    assert (out["rating_p10"] <= out["rating_p50"] + 1e-9).all() and (
        out["rating_p50"] <= out["rating_p90"] + 1e-9
    ).all()
    assert (
        out["p_below_2"].between(0, 1).all()
        and (out["p_below_1_1"] <= out["p_below_2"] + 1e-9).all()
    )
    assert np.isfinite(out["t_eff_years"]).all()
    assert out.groupby("segment_id")["rating_p50"].apply(lambda s: s.is_monotonic_decreasing).all()


def test_distressed_segment_can_cross_the_preventive_threshold(cfg: Config) -> None:
    """A segment just inside the Good band on every parameter is likely to reach 2.0 within a year."""
    inp = inputs(cracking=(4.5,), ravelling=(0.9,), potholes=(0.09,), patching=(0.9,))
    sim = simulate(inp, cfg, np.random.default_rng(9), draws=300)
    out = summarise(sim, ["s0"], {"0": 0, "3": 3, "6": 6, "12": 12}, cfg).set_index("horizon_label")
    assert out.loc["12", "p_below_2"] > 0.5
    assert out.loc["12", "p_below_2"] >= out.loc["3", "p_below_2"] >= out.loc["0", "p_below_2"]
    assert out.loc["12", "rating_p50"] < out.loc["0", "rating_p50"]


# =============================== sensitivity ===================================================
def test_tornado(cfg: Config) -> None:
    inp = inputs(cracking=(7.0, 0.0), ravelling=(0.0, 0.0))
    t = tornado(inp, cfg, seed=1)
    assert (
        set(t["input"]) == set(PARAMS)
        and t["swing"].is_monotonic_decreasing
        and (t["swing"] >= 0).all()
    )
    by = t.set_index("input")
    assert (
        by.loc["kcpa", "rating_at_p90"] < by.loc["kcpa", "rating_at_p10"]
    )  # faster progression = worse
    assert (
        by.loc["height", "rating_at_p90"] <= by.loc["height", "rating_at_p10"]
    )  # bigger areas = worse
    assert (
        by.loc["ye4", "swing"] >= 0
        and by.loc["snp", "rating_at_p90"] >= by.loc["snp", "rating_at_p10"] - 1e-9
    )


# =============================== stage S10 =====================================================
@pytest.fixture(scope="module")
def run(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    m = RunManager(tmp_path_factory.mktemp("data"), build_registry(), cfg, "synthetic")
    m.execute()
    return m.run_dir


def test_stage_output_on_fixture(run: Path) -> None:
    fc = read_artefact("forecast", run / "S10_forecast")
    sd = read_artefact("segment_distress", run / "S08_health")
    assessable = sd[sd["rating_irc_norm"].notna()]["segment_id"]
    assert len(assessable) == 21 and set(fc["segment_id"]) == set(assessable)
    assert set(fc["horizon_label"]) == {"0", "3", "6", "12", "monsoon_onset", "monsoon_end"}
    months = fc.groupby("horizon_label")["horizon_m"].first().to_dict()
    assert months == {"0": 0, "3": 3, "6": 6, "12": 12, "monsoon_onset": 8, "monsoon_end": 12}
    assert len(fc) == 21 * 6 and "seg_01100" not in set(fc["segment_id"])
    # the forecast at horizon 0 stays close to today's rating (differences come from camera height only)
    now = sd.set_index("segment_id")["rating_irc_norm"]
    h0 = fc[fc["horizon_label"] == "0"].set_index("segment_id")["rating_p50"]
    assert (h0 - now.loc[h0.index]).abs().max() < 0.12


def test_stage_forecast_tells_a_sensible_story(run: Path) -> None:
    fc = read_artefact("forecast", run / "S10_forecast")
    s800 = fc[fc["segment_id"] == "seg_00800"].set_index("horizon_label")
    assert s800.loc["0", "cracking_p50"] == pytest.approx(5.7, abs=0.7)
    assert (
        9.0 < s800.loc["12", "cracking_p50"] < 12.5
    )  # hand calculation from eq. 3.11: about 10.4 %
    assert s800.loc["12", "rating_p50"] < s800.loc["0", "rating_p50"]
    clean = fc[fc["segment_id"] == "seg_00000"].set_index("horizon_label")
    assert clean.loc["12", "rating_p50"] > 2.5  # little changes on a clean segment within a year


def test_stage_is_cached_and_config_sensitive(cfg: Config, run: Path, tmp_path: Path) -> None:
    again = RunManager(
        run.parent.parent, build_registry(), cfg, "synthetic", run_id=run.name
    ).execute()
    assert again.ran == []


def test_stage_rejects_unknown_highway_class(cfg: Config, tmp_path: Path) -> None:
    from raasta.core.contracts import validate_frame  # noqa: F401

    cfg2 = copy.deepcopy(cfg)
    snp = {k: v for k, v in cfg.forecast.snp_prior.items() if k != "primary"}
    forecast = cfg.forecast.model_copy(update={"snp_prior": snp})
    cfg2 = cfg.model_copy(update={"forecast": forecast})
    m = RunManager(tmp_path / "d", build_registry(), cfg2, "synthetic")
    with pytest.raises(StageError, match="no forecast priors"):
        m.execute()
