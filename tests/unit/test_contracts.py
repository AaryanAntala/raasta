"""Tests for artefact contracts and artefact IO (task A3, PLAN §6)."""

from __future__ import annotations

import typing
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pytest
from shapely.geometry import LineString, Point
from typer.testing import CliRunner

from raasta.cli import app
from raasta.core.artefacts import read_artefact, write_artefact
from raasta.core.contracts import (
    CONTRACTS,
    GEOMETRY_COLUMN,
    ContractError,
    Row,
    arrow_schema,
    columns,
    empty_frame,
    get_contract,
    render_contracts_markdown,
    validate_frame,
    validate_rows,
)
from tests.helpers import sample_frame

ALL = sorted(CONTRACTS)


# ---- registry sanity ------------------------------------------------------------------------
def test_every_contract_is_wellformed() -> None:
    assert len(ALL) == 22
    for name in ALL:
        c = get_contract(name)
        assert issubclass(c.model, Row)
        cols = columns(name)
        assert cols, name
        assert len({x.name for x in cols}) == len(cols)
        schema = arrow_schema(name)
        assert schema.names[: len(cols)] == [x.name for x in cols]
        assert c.stage.startswith("S")
        if c.is_geo:
            assert schema.names[-1] == GEOMETRY_COLUMN
        assert GEOMETRY_COLUMN not in {x.name for x in cols}


def test_plan_section6_core_columns_present() -> None:
    """Spot-check that column names from PLAN §6 are present."""
    expect = {
        "images": {"image_id", "captured_at", "heading_deg", "make", "sha256", "quality_score"},
        "images_qc": {"image_id", "keep", "blur_var", "chainage_m", "offset_m", "bin_id"},
        "detections": {"det_id", "class_id", "score", "x1", "y2", "model_version"},
        "projections": {"ground_x_m", "extent_lo_m2", "range_m", "valid", "reason"},
        "observations": {"obs_id", "kind", "n_views", "best_det_id", "condition_score"},
        "segments": {"segment_id", "coverage_frac", "assessable"},
        "segment_distress": {"rating_irc_norm", "rating_irc_published", "band", "rating_params"},
        "segment_drainage": {"state", "n_images", "df_hdm4"},
        "forecast": {"horizon_m", "rating_p50", "p_below_2", "p_below_1_1", "t_eff_years"},
        "requirements": {"window_start_m", "criticality", "citation", "rule_status"},
        "findings": {"finding_type", "evidence_image_ids", "matched_obs_id", "citation"},
        "interventions": {"benefit_pav_lo", "delay_cost_12m_hi", "trigger_month", "must_do"},
        "monsoon_readiness": {"p_below_2_monsoon_end", "hotspot"},
        "resurvey": {"reasons", "n_critical_requirements_blocked", "recommended_action"},
    }
    for name, cols in expect.items():
        have = {c.name for c in columns(name)}
        assert cols <= have, f"{name} lacks {cols - have}"


def test_unknown_artefact() -> None:
    with pytest.raises(ContractError):
        get_contract("nope")


# ---- schema derivation ----------------------------------------------------------------------
def test_schema_types_and_nullability() -> None:
    by_name = {c.name: c for c in columns("images")}
    assert by_name["image_id"].arrow_type == pa.string() and not by_name["image_id"].nullable
    assert by_name["captured_at"].arrow_type == pa.timestamp("us", tz="UTC")
    assert by_name["width"].arrow_type == pa.int64()
    assert by_name["fx"].nullable and by_name["fx"].arrow_type == pa.float64()
    assert by_name["position_is_computed"].arrow_type == pa.bool_()
    assert columns("findings")[7 - 1].name == "criticality"  # model order is stable
    f = {c.name: c for c in columns("findings")}
    assert f["evidence_image_ids"].arrow_type == pa.list_(pa.string())
    assert f["finding_type"].literal is not None and "missing" in f["finding_type"].literal
    assert {c.name: c for c in columns("centreline")}["osm_way_ids"].arrow_type == pa.list_(
        pa.int64()
    )
    assert {c.name: c for c in columns("plans")}["params"].is_json


# ---- round trip for every artefact ---------------------------------------------------------
@pytest.mark.parametrize("name", ALL)
def test_round_trip(name: str, tmp_path: Path) -> None:
    df = sample_frame(name)
    path = write_artefact(name, df, tmp_path)
    assert path.name == get_contract(name).filename
    back = read_artefact(name, tmp_path)
    assert len(back) == 2
    assert list(back.columns[: len(columns(name))]) == [c.name for c in columns(name)]
    again = validate_frame(name, back)
    pd.testing.assert_frame_equal(
        pd.DataFrame(back.drop(columns=[GEOMETRY_COLUMN], errors="ignore")),
        pd.DataFrame(again.drop(columns=[GEOMETRY_COLUMN], errors="ignore")),
    )
    if get_contract(name).is_geo:
        assert isinstance(back, gpd.GeoDataFrame)
        assert back.crs.to_epsg() == 4326


@pytest.mark.parametrize("name", ALL)
def test_empty_frame_is_valid_and_round_trips(name: str, tmp_path: Path) -> None:
    empty = empty_frame(name)
    assert len(empty) == 0
    write_artefact(name, empty, tmp_path)
    assert len(read_artefact(name, tmp_path)) == 0


@pytest.mark.parametrize("name", ALL)
def test_rows_validate_through_pydantic(name: str) -> None:
    df = sample_frame(name)
    rows = df.drop(columns=[GEOMETRY_COLUMN], errors="ignore").to_dict("records")
    assert len(validate_rows(name, rows)) == 2


# ---- failure modes ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ALL)
def test_missing_column_fails(name: str) -> None:
    df = sample_frame(name)
    victim = columns(name)[0].name
    with pytest.raises(ContractError, match="missing columns"):
        validate_frame(name, df.drop(columns=[victim]))


def test_extra_column_fails() -> None:
    df = sample_frame("detections")
    df["bonus"] = 1
    with pytest.raises(ContractError, match="unexpected columns"):
        validate_frame("detections", df)


def test_null_in_required_column_fails() -> None:
    df = sample_frame("detections")
    df.loc[0, "score"] = None
    with pytest.raises(ContractError, match="null"):
        validate_frame("detections", df)


def test_nulls_allowed_in_nullable_columns() -> None:
    df = sample_frame("images")
    df["fx"] = None
    out = validate_frame("images", df)
    assert out["fx"].isna().all()


def test_wrong_type_fails() -> None:
    df = sample_frame("detections")
    df["class_id"] = ["a", "b"]
    with pytest.raises(ContractError, match="type mismatch"):
        validate_frame("detections", df)


def test_value_outside_literal_fails() -> None:
    df = sample_frame("findings")
    df.loc[0, "finding_type"] = "kind_of_missing"
    with pytest.raises(ContractError, match="not in"):
        validate_frame("findings", df)


def test_duplicate_key_fails() -> None:
    df = sample_frame("segments")
    df.loc[1, "segment_id"] = df.loc[0, "segment_id"]
    with pytest.raises(ContractError, match="duplicate key"):
        validate_frame("segments", df)


def test_composite_key_allows_same_first_part() -> None:
    df = pd.DataFrame(
        {
            "segment_id": ["s1", "s1"],
            "side": ["L", "R"],
            "state": ["drain_clear", "drain_blocked"],
            "confidence": [0.9, 0.8],
            "n_images": [4, 5],
            "df_hdm4": [1.5, 3.5],
        }
    )
    assert len(validate_frame("segment_drainage", df)) == 2
    df.loc[1, "side"] = "L"
    with pytest.raises(ContractError, match="duplicate key"):
        validate_frame("segment_drainage", df)


def test_naive_timestamps_rejected() -> None:
    df = sample_frame("images")
    df["captured_at"] = pd.Timestamp("2026-01-01")  # naive
    with pytest.raises(ContractError, match="timezone-aware UTC"):
        validate_frame("images", df)


def test_non_utc_timestamps_rejected() -> None:
    df = sample_frame("images")
    df["captured_at"] = pd.Timestamp("2026-01-01", tz="Asia/Kolkata")
    with pytest.raises(ContractError, match="timezone-aware UTC"):
        validate_frame("images", df)


def test_geo_requires_geodataframe_and_crs() -> None:
    plain = pd.DataFrame(sample_frame("segments").drop(columns=[GEOMETRY_COLUMN]))
    plain[GEOMETRY_COLUMN] = [LineString([(0, 0), (1, 1)])] * 2
    with pytest.raises(ContractError, match="GeoDataFrame"):
        validate_frame("segments", plain)

    gdf = sample_frame("segments").set_crs("EPSG:32643", allow_override=True)
    with pytest.raises(ContractError, match="CRS"):
        validate_frame("segments", gdf)


def test_geo_geometry_type_and_nulls() -> None:
    bad = sample_frame("segments")
    bad[GEOMETRY_COLUMN] = [Point(0, 0), Point(1, 1)]
    with pytest.raises(ContractError, match="geometry types"):
        validate_frame("segments", bad)

    with_null = sample_frame("segments")
    with_null.loc[0, GEOMETRY_COLUMN] = None
    with pytest.raises(ContractError, match="null or empty"):
        validate_frame("segments", with_null)


def test_non_geo_rejects_geometry_column() -> None:
    df = sample_frame("detections")
    df[GEOMETRY_COLUMN] = Point(0, 0)
    with pytest.raises(ContractError, match="geometry"):
        validate_frame("detections", df)


def test_read_missing_artefact(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_artefact("images", tmp_path)


def test_nullable_int_survives_round_trip(tmp_path: Path) -> None:
    df = sample_frame("images_qc")
    df["bin_id"] = [3, None]
    write_artefact("images_qc", df, tmp_path)
    back = read_artefact("images_qc", tmp_path)
    assert back["bin_id"].iloc[0] == 3 and pd.isna(back["bin_id"].iloc[1])
    assert str(back["bin_id"].dtype) == "Int64"


def test_list_columns_round_trip(tmp_path: Path) -> None:
    df = sample_frame("findings")
    df["evidence_image_ids"] = [["img1", "img2"], []]
    write_artefact("findings", df, tmp_path)
    back = read_artefact("findings", tmp_path)
    assert list(back["evidence_image_ids"].iloc[0]) == ["img1", "img2"]
    assert list(back["evidence_image_ids"].iloc[1]) == []


# ---- every Literal vocabulary is a plain string vocabulary ---------------------------------
def test_literals_are_strings() -> None:
    for name in ALL:
        for c in columns(name):
            if c.literal is not None:
                assert all(isinstance(v, str) for v in c.literal)
                assert typing.get_origin(c.py_type) is not None or c.literal


# ---- docs ------------------------------------------------------------------------------------
def test_contracts_markdown_matches_committed_doc() -> None:
    doc = Path(__file__).resolve().parents[2] / "docs" / "contracts.md"
    assert doc.exists(), "run `make docs-contracts`"
    assert doc.read_text(encoding="utf-8") == render_contracts_markdown() + "\n"


def test_cli_docs_contracts(tmp_path: Path) -> None:
    out = tmp_path / "c.md"
    result = CliRunner().invoke(app, ["docs", "contracts", "--out", str(out)])
    assert result.exit_code == 0
    assert "`findings`" in out.read_text()
