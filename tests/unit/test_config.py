"""Tests for the config system (task A2, PLAN §0 rule 2, Appendix A)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from raasta.cli import app
from raasta.core.config import (
    INTERNAL_KEYS,
    SECTION_NAMES,
    Config,
    ConfigError,
    Sourced,
    contains_internal_keys,
    default_config_dir,
    load_config,
    provisional_items,
    strip_internal,
)

REAL_DIR = default_config_dir()


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(REAL_DIR)


@pytest.fixture
def cfg_copy(tmp_path: Path) -> Path:
    """A writable copy of the real configs for mutation tests."""
    dst = tmp_path / "configs"
    shutil.copytree(REAL_DIR, dst)
    return dst


def _edit_yaml(path: Path, mutate) -> None:  # type: ignore[no-untyped-def]
    data = yaml.safe_load(path.read_text())
    mutate(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


# ---- loads and basic shape ----------------------------------------------------------------
def test_real_configs_load(cfg: Config) -> None:
    assert set(SECTION_NAMES) == {
        "pipeline",
        "taxonomy",
        "models",
        "irc82",
        "forecast",
        "treatments",
        "costs",
        "safety",
        "rules",
        "corridors",
    }
    assert "synthetic" in cfg.corridors


# ---- PLAN Appendix A: IRC:82 values must match exactly -------------------------------------
IRC82_EXPECTED = {
    # name: (poor_above, good_below, weight, unit)
    "cracking": (10, 5, 1.00, "%"),
    "ravelling": (10, 1, 0.75, "%"),
    "potholes": (1, 0.1, 0.50, "%"),
    "shoving": (1, 0.1, 1.00, "%"),
    "patching": (10, 1, 0.75, "%"),
    "settlement": (5, 1, 0.75, "%"),
    "rut_depth": (10, 5, 1.00, "mm"),
}


@pytest.mark.parametrize("name", list(IRC82_EXPECTED))
def test_irc82_matches_appendix_a(cfg: Config, name: str) -> None:
    poor, good, weight, unit = IRC82_EXPECTED[name]
    p = cfg.irc82.highway[name]
    assert p.poor_above.value == poor
    assert p.good_below.value == good
    assert p.weight.value == weight
    assert p.unit == unit
    assert p.poor_above.status == "verified"
    assert p.weight.status == "verified"


def test_irc82_bands_and_levels(cfg: Config) -> None:
    b = cfg.irc82.bands
    assert (b.poor_max.value, b.fair_max.value, b.good_max.value) == (1.0, 2.0, 3.0)
    assert cfg.irc82.preventive_before_rating.value == 2.0


def test_irc82_imagery_observability(cfg: Config) -> None:
    observable = {k for k, v in cfg.irc82.highway.items() if v.observable_from_imagery}
    assert observable == {"cracking", "ravelling", "potholes", "patching"}


# ---- PLAN Appendix A: IRC:67 tables ---------------------------------------------------------
def test_irc67_siting_distance_table(cfg: Config) -> None:
    rows = [
        (r.speed_max_kmh, r.distance_min_m.value, r.distance_max_m.value, r.sign_size_mm)
        for r in cfg.rules.tables.siting_distance
    ]
    assert rows == [
        (50, 45, 45, 600),
        (65, 45, 110, 750),
        (80, 110, 180, 900),
        (None, 180, 245, 1200),
    ]


def test_irc67_chevron_table(cfg: Config) -> None:
    rows = [
        (r.radius_m, r.on_curve_m.value, r.before_curve_m.value)
        for r in cfg.rules.tables.chevron_spacing
    ]
    assert rows == [
        (50, 15, 30),
        (100, 20, 40),
        (200, 30, 60),
        (300, 45, 90),
        (400, 60, 120),
        (500, 70, 140),
        (501, 80, 150),
    ]


def test_irc67_warrants(cfg: Config) -> None:
    w = cfg.rules.tables.warrants
    assert w.curve_speed_diff_kmh.value == 15
    assert w.reverse_bend_max_tangent_m_plain.value == 120
    assert w.reverse_bend_max_tangent_m_hills.value == 30
    assert [s.value for s in w.level_crossing_second_sign_m] == [50, 100]


def test_hdm4_verified_coefficients(cfg: Config) -> None:
    h = cfg.forecast.hdm4
    assert (h.ica_a0.value, h.ica_a1.value, h.ica_a2.value) == (4.21, 0.14, 17.1)
    assert (h.aca_c0.value, h.aca_exp.value) == (0.2996, 0.28)
    assert (h.irv_a.value, h.irv_b.value) == (100, 0.156)
    assert (h.arv_c0.value, h.arv_c1.value, h.arv_exp.value) == (0.36, 1.8, 0.352)
    assert (h.wet_dry_a.value, h.wet_dry_b.value, h.wet_dry_c.value) == (0.075, 0.01, 0.02)


def test_vsl_rule_of_thumb(cfg: Config) -> None:
    assert cfg.safety.vsl_multiplier.value == 70
    assert cfg.safety.vsl_multiplier_range == (60, 80)


# ---- taxonomy ------------------------------------------------------------------------------
def test_taxonomy_ids_and_mapping(cfg: Config) -> None:
    a = cfg.taxonomy.model_a.ids()
    assert list(a) == [
        "pothole",
        "alligator_crack",
        "longitudinal_crack",
        "transverse_crack",
        "ravelling",
        "patch",
        "edge_break",
    ]
    assert list(a.values()) == list(range(7))
    assert cfg.taxonomy.model_b.ids() == {
        "traffic_sign": 0,
        "marking_faded": 1,
        "crash_barrier": 2,
        "delineator": 3,
    }
    assert cfg.taxonomy.rdd2022["D20"].cls == "alligator_crack"
    assert cfg.taxonomy.rdd2022["D44"].model == "B"
    assert cfg.taxonomy.rdd2022["D43"].model == "drop"


def test_every_rule_sign_type_is_known(cfg: Config) -> None:
    known = set(cfg.taxonomy.sign_types)
    for rule in cfg.rules.rules:
        for req in rule.require:
            st = req.sign_type
            if st and "{" not in st:
                assert st in known, f"{rule.id}: unknown sign type {st}"


def test_models_registry_has_all_roles(cfg: Config) -> None:
    assert set(cfg.models.registry) == {"A", "B", "C", "D", "E"}
    assert all(m.licence_tier in {"poc", "production"} for m in cfg.models.registry.values())


# ---- rejection cases -----------------------------------------------------------------------
def test_sourced_requires_source_and_valid_status() -> None:
    with pytest.raises(ValidationError):
        Sourced[float].model_validate({"value": 1.0, "status": "verified"})
    with pytest.raises(ValidationError):
        Sourced[float].model_validate({"value": 1.0, "source": "x doc", "status": "maybe"})
    with pytest.raises(ValidationError):
        Sourced[float].model_validate({"value": 1.0, "source": "ab", "status": "verified"})


def test_unknown_key_rejected(cfg_copy: Path) -> None:
    _edit_yaml(cfg_copy / "pipeline.yaml", lambda d: d.update({"surprise": 1}))
    with pytest.raises(ConfigError):
        load_config(cfg_copy)


def test_good_below_must_be_below_poor_above(cfg_copy: Path) -> None:
    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["highway"]["cracking"]["good_below"]["value"] = 20

    _edit_yaml(cfg_copy / "irc82.yaml", mutate)
    with pytest.raises(ConfigError):
        load_config(cfg_copy)


def test_missing_irc_parameter_rejected(cfg_copy: Path) -> None:
    _edit_yaml(cfg_copy / "irc82.yaml", lambda d: d["highway"].pop("shoving"))
    with pytest.raises(ConfigError):
        load_config(cfg_copy)


def test_treatment_with_unknown_cost_item_rejected(cfg_copy: Path) -> None:
    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["treatments"][0]["cost_item"] = "does_not_exist"

    _edit_yaml(cfg_copy / "treatments.yaml", mutate)
    with pytest.raises(ConfigError):
        load_config(cfg_copy)


def test_duplicate_rule_ids_rejected(cfg_copy: Path) -> None:
    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["rules"].append(dict(d["rules"][0]))

    _edit_yaml(cfg_copy / "rules" / "irc_rules.yaml", mutate)
    with pytest.raises(ConfigError):
        load_config(cfg_copy)


def test_monsoon_weights_must_sum_to_one(cfg_copy: Path) -> None:
    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["monsoon"]["monthly_rainfall_weights"]["value"][0] = 0.5

    _edit_yaml(cfg_copy / "forecast.yaml", mutate)
    with pytest.raises(ConfigError):
        load_config(cfg_copy)


def test_missing_file_and_dir() -> None:
    with pytest.raises(ConfigError):
        load_config(Path("/nonexistent/configs"))


def test_corridor_file_name_must_match_id(cfg_copy: Path) -> None:
    _edit_yaml(cfg_copy / "corridors" / "synthetic.yaml", lambda d: d.update({"id": "other"}))
    with pytest.raises(ConfigError):
        load_config(cfg_copy)


# ---- internal metadata stripping (PLAN §0 rule 5) -------------------------------------------
def test_strip_internal_removes_all_internal_keys(cfg: Config) -> None:
    raw = cfg.model_dump(mode="python")
    assert contains_internal_keys(raw)  # the raw dump does carry them
    plain = cfg.plain()
    assert not contains_internal_keys(plain)
    assert INTERNAL_KEYS.isdisjoint(_all_keys(plain))


def test_strip_internal_collapses_sourced_values(cfg: Config) -> None:
    plain = cfg.plain()
    assert plain["irc82"]["highway"]["cracking"]["poor_above"] == 10
    assert plain["irc82"]["highway"]["cracking"]["weight"] == 1.0
    assert plain["rules"]["tables"]["warrants"]["curve_speed_diff_kmh"] == 15
    assert strip_internal(Sourced[float](value=3.0, source="doc x", status="verified")) == 3.0


def test_strip_internal_on_plain_structures() -> None:
    data = {"a": 1, "status": "x", "n": [{"licence_tier": "poc", "k": 2}], "s": {"source": "q"}}
    out = strip_internal(data)
    assert out == {"a": 1, "n": [{"k": 2}], "s": {}}


def _all_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys |= _all_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            keys |= _all_keys(v)
    return keys


# ---- section hashes (cache keys for task A4) -------------------------------------------------
def test_section_hashes_are_stable_and_sensitive(cfg: Config, cfg_copy: Path) -> None:
    again = load_config(REAL_DIR)
    assert cfg.section_hashes() == again.section_hashes()

    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["draws"] = 123

    _edit_yaml(cfg_copy / "forecast.yaml", mutate)
    changed = load_config(cfg_copy)
    before, after = cfg.section_hashes(), changed.section_hashes()
    assert before["forecast"] != after["forecast"]
    assert all(before[k] == after[k] for k in SECTION_NAMES if k != "forecast")


def test_unknown_section_hash_raises(cfg: Config) -> None:
    with pytest.raises(KeyError):
        cfg.section_hash("nope")


# ---- audit and CLI ---------------------------------------------------------------------------
def test_provisional_audit_lists_known_placeholders(cfg: Config) -> None:
    items = provisional_items(cfg)
    paths = {p for p, _ in items}
    assert items, "there must be provisional values until the verification backlog is done"
    assert any(p.startswith("costs.items.crack_seal") for p in paths)
    assert any(p.startswith("safety.baseline_fsi_per_km_year") for p in paths)
    assert not any(p.startswith("safety.gdp_per_capita_inr") for p in paths)  # verified from MoSPI
    # Verified IRC:82 values are not in the backlog.
    assert not any(p.startswith("irc82.highway.cracking.poor_above") for p in paths)
    # Provisional rules appear too.
    assert "rules.rules[2]" in paths  # CHEVRONS


def test_cli_validate_and_audit() -> None:
    runner = CliRunner()
    ok = runner.invoke(app, ["config", "validate"])
    assert ok.exit_code == 0, ok.output
    assert "OK:" in ok.stdout
    audit = runner.invoke(app, ["config", "audit"])
    assert audit.exit_code == 0
    assert "provisional values" in audit.stdout


def test_cli_validate_reports_errors(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["config", "validate", "--dir", str(tmp_path / "missing")])
    assert result.exit_code == 1
