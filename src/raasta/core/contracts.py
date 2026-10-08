"""Artefact contracts: the files stages exchange (PLAN §6).

Each artefact is described once, as a Pydantic row model. The Arrow schema, nullability, allowed
values, keys and the generated ``docs/contracts.md`` are all derived from that single definition,
so they cannot drift apart. Column names and meaning follow PLAN §6; additions made while
implementing are recorded in ``docs/decisions.md`` (ADR-002).

Conventions
-----------
* Geometries are stored in EPSG:4326 in a column named ``geometry`` (GeoParquet). Computations use
  the corridor's metric CRS (``core.geo``).
* Chainage is metres from the corridor start along the centreline in the survey direction.
* ``JsonText`` columns hold JSON documents as strings.
* Timestamps are timezone-aware UTC.
"""

from __future__ import annotations

import functools
import types
import typing
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import geopandas as gpd
import pandas as pd
import pyarrow as pa
from pydantic import BaseModel, ConfigDict

JsonText = Annotated[str, "json"]

CRS_WGS84 = "EPSG:4326"
GEOMETRY_COLUMN = "geometry"


class ContractError(ValueError):
    """Raised when a table does not satisfy its artefact contract."""


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------------
# Literal vocabularies
# --------------------------------------------------------------------------------------------
Side = Literal["L", "R", "C"]
SideLR = Literal["L", "R"]
DetModel = Literal["A", "B"]
Classifier = Literal["C", "D", "E"]
ObsKind = Literal["distress", "asset"]
Band = Literal["Poor", "Fair", "Good"]
DrainState = Literal["drain_clear", "drain_blocked", "no_drain_visible", "not_visible"]
HorizonLabel = Literal["0", "3", "6", "12", "monsoon_onset", "monsoon_end"]
FindingType = Literal[
    "missing", "damaged", "faded", "obscured", "present_ok", "not_assessable", "distress"
]
Criticality = Literal["critical", "major", "advisory"]
RuleStatus = Literal["verified", "provisional"]
AssetType = Literal["traffic_sign", "crash_barrier", "delineator", "marking", "pavement"]
FeatureType = Literal[
    "curve",
    "reverse_bend",
    "junction",
    "school",
    "bridge",
    "water",
    "level_crossing",
    "embankment",
]
Scenario = Literal["standard", "pre_monsoon"]
TargetType = Literal["segment", "finding"]


# --------------------------------------------------------------------------------------------
# Row models (one per artefact)
# --------------------------------------------------------------------------------------------
class ImageRow(Row):
    """S01 ``images``: candidate street-level images."""

    image_id: str
    source: str
    sequence_id: str
    captured_at: datetime
    lon: float
    lat: float
    heading_deg: float | None
    position_is_computed: bool
    camera_type: str
    fx: float | None
    fy: float | None
    cx: float | None
    cy: float | None
    k1: float | None
    k2: float | None
    width: int
    height: int
    make: str | None
    model: str | None
    quality_score: float | None
    local_path: str
    sha256: str


class ImageQcRow(Row):
    """S01 ``images_qc``: quality control and distance-bin selection."""

    image_id: str
    keep: bool
    reason: str | None
    blur_var: float | None
    chainage_m: float | None
    offset_m: float | None
    heading_delta_deg: float | None
    bin_id: int | None
    is_night: bool


class BlurLogRow(Row):
    """S02 ``blur_log``: privacy blurring log."""

    image_id: str
    n_faces: int
    n_plates: int
    blurred_path: str
    model_version: str


class DetectionRow(Row):
    """S03 ``detections``: detector output in pixel coordinates."""

    det_id: str
    image_id: str
    model: DetModel
    class_id: int
    class_name: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    model_version: str


class CropLabelRow(Row):
    """S03 ``crop_labels``: crop classifier output (sign type/condition, drainage)."""

    det_id: str | None
    image_id: str
    side: SideLR | None
    classifier: Classifier
    label: str
    score: float


class CentrelineRow(Row):
    """S06 ``centreline`` (LineString): the corridor road centreline."""

    corridor_id: str
    length_m: float
    osm_way_ids: list[int]
    carriageway_width_m: float
    lanes: int | None
    maxspeed_kmh: float | None
    highway_class: str
    width_profile: (
        JsonText | None
    )  # [[start_m, end_m, width_m], ...]; None = carriageway_width_m throughout


class ProjectionRow(Row):
    """S04 ``projections``: ground projection of each detection."""

    det_id: str
    ground_x_m: float | None
    ground_z_m: float | None
    lon: float | None
    lat: float | None
    chainage_m: float | None
    offset_m: float | None
    side: Side | None
    extent_m2: float | None
    extent_lo_m2: float | None
    extent_hi_m2: float | None
    along_m: float | None
    across_m: float | None
    range_m: float | None
    valid: bool
    reason: str | None
    truncated: (
        bool  # ground box cut at the far range limit: its extent covers only the part within range
    )
    calibration_ratio: float | None


class ObservationRow(Row):
    """S05 ``observations`` (Point): de-duplicated physical objects."""

    obs_id: str
    kind: ObsKind
    class_name: str
    chainage_m: float
    offset_m: float
    side: Side
    extent_m2: float | None
    extent_lo_m2: float | None
    extent_hi_m2: float | None
    along_m: float | None
    across_m: float | None
    n_views: int
    best_det_id: str
    best_image_id: str
    mean_score: float
    sign_type: str | None
    condition: str | None
    condition_score: float | None


class SegmentRow(Row):
    """S07 ``segments`` (LineString slice of the centreline): 100 m segments."""

    segment_id: str
    ch_start_m: float
    ch_end_m: float
    area_m2: float
    imaged_area_m2: float
    coverage_frac: float
    assessable: bool


class SegmentDistressRow(Row):
    """S08 ``segment_distress``: IRC:82 quantities and rating per segment."""

    segment_id: str
    cracking_pct: float | None
    cracking_lo: float | None
    cracking_hi: float | None
    ravelling_pct: float | None
    ravelling_lo: float | None
    ravelling_hi: float | None
    potholes_pct: float | None
    potholes_lo: float | None
    potholes_hi: float | None
    patching_pct: float | None
    patching_lo: float | None
    patching_hi: float | None
    edge_break_m: float | None
    rating_params: JsonText
    rating_irc_norm: float | None
    rating_irc_published: float | None
    rating_lo: float | None
    rating_hi: float | None
    band: Band | None
    n_params_assessed: int


class SegmentDrainageRow(Row):
    """S09 ``segment_drainage``: drainage state per segment and side."""

    segment_id: str
    side: SideLR
    state: DrainState
    confidence: float
    n_images: int
    df_hdm4: float


class ForecastRow(Row):
    """S10 ``forecast``: rating forecast per segment and horizon (months)."""

    segment_id: str
    horizon_m: int
    horizon_label: HorizonLabel
    rating_p10: float
    rating_p50: float
    rating_p90: float
    cracking_p50: float
    ravelling_p50: float | None
    potholes_p50: float
    p_below_2: float
    p_below_1_1: float
    t_eff_years: float


class GeometryFeatureRow(Row):
    """S11 ``geometry_features`` (any geometry): curves, junctions, schools, bridges, ..."""

    feature_id: str
    type: FeatureType
    ch_start_m: float
    ch_end_m: float
    side: Side | None
    attrs: JsonText


class RequirementRow(Row):
    """S12 ``requirements``: what should exist, derived from rules and geometry."""

    req_id: str
    rule_id: str
    feature_id: str
    asset_type: AssetType
    sign_type: str | None
    side: str
    window_start_m: float
    window_end_m: float
    direction: str | None
    spacing_m: float | None
    expected_count: int | None
    criticality: Criticality
    citation: str
    rule_status: RuleStatus


LATE_NULLABLE: dict[str, tuple[str, ...]] = {"findings": ("detail",)}


class FindingRow(Row):
    """S13 ``findings``: typed compliance and condition findings with evidence."""

    finding_id: str
    req_id: str | None
    obs_id: str | None
    rule_id: str | None
    asset_type: AssetType | None
    finding_type: FindingType
    criticality: Criticality | None
    chainage_m: float
    evidence_image_ids: list[str]
    matched_obs_id: str | None
    confidence: float | None
    citation: str | None
    rule_status: RuleStatus | None
    detail: (
        str | None
    )  # plain-language account of a pavement-distress finding (None for asset findings)


class InterventionRow(Row):
    """S14 ``interventions``: candidate works with cost, benefit and cost of waiting."""

    iv_id: str
    group_id: str | None
    target_type: TargetType
    target_id: str
    treatment_code: str
    qty: float
    unit: str
    cost_inr: float
    benefit_pav_inr: float
    benefit_pav_lo: float
    benefit_pav_hi: float
    benefit_safety_inr: float
    benefit_safety_lo: float
    benefit_safety_hi: float
    delay_cost_3m: float
    delay_cost_3m_lo: float
    delay_cost_3m_hi: float
    delay_cost_6m: float
    delay_cost_6m_lo: float
    delay_cost_6m_hi: float
    delay_cost_12m: float
    delay_cost_12m_lo: float
    delay_cost_12m_hi: float
    trigger_month: int | None
    must_do: bool
    rating_now: float | None
    conflicts_with: list[str]
    rationale: str
    citations: list[str]


class MonsoonReadinessRow(Row):
    """F15 ``monsoon_readiness``: per-segment monsoon readiness and hotspots."""

    segment_id: str
    p_below_2_monsoon_end: float | None
    drain_state_left: DrainState
    drain_state_right: DrainState
    hotspot: bool


class ResurveyRow(Row):
    """F16 ``resurvey`` (S18): stretches where the system is blind."""

    stretch_id: str
    ch_start_m: float
    ch_end_m: float
    length_m: float
    reasons: list[str]
    coverage_frac: float
    n_critical_requirements_blocked: int
    last_capture_date: datetime | None
    recommended_action: str


class PlanRow(Row):
    """S15 ``plans``: stored optimiser results."""

    plan_id: str
    budget_inr: float
    scenario: Scenario
    params: JsonText
    selected_iv_ids: list[str]
    totals: JsonText
    deferred: JsonText
    deferred_cost_of_waiting: JsonText
    created_at: datetime


class FrontierRow(Row):
    """S15 ``frontier``: benefit versus budget curve."""

    scenario: Scenario
    budget_inr: float
    cost_inr: float
    benefit_p50: float
    benefit_lo: float
    benefit_hi: float
    n_selected: int


class SensitivityRow(Row):
    """S15 ``sensitivity``: plan robustness under alternate assumptions."""

    scenario: Scenario
    assumption: str
    jaccard: float
    kendall_tau: float | None
    n_selected: int


# --------------------------------------------------------------------------------------------
# Contract registry
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Contract:
    name: str
    stage: str
    model: type[Row]
    key: tuple[str, ...]
    geometry: tuple[str, ...] | None = None  # allowed shapely geometry types, None = no geometry

    @property
    def description(self) -> str:
        return (self.model.__doc__ or "").strip().replace("``", "`")

    @property
    def is_geo(self) -> bool:
        return self.geometry is not None

    @property
    def filename(self) -> str:
        return f"{self.name}.geoparquet" if self.is_geo else f"{self.name}.parquet"


_POINT = ("Point",)
_LINE = ("LineString",)
_ANY_GEOM = ("Point", "LineString", "Polygon", "MultiPoint", "MultiLineString", "MultiPolygon")

CONTRACTS: dict[str, Contract] = {
    c.name: c
    for c in [
        Contract("images", "S01", ImageRow, ("image_id",)),
        Contract("images_qc", "S01", ImageQcRow, ("image_id",)),
        Contract("blur_log", "S02", BlurLogRow, ("image_id",)),
        Contract("detections", "S03", DetectionRow, ("det_id",)),
        Contract("crop_labels", "S03", CropLabelRow, ()),
        Contract("centreline", "S06", CentrelineRow, ("corridor_id",), geometry=_LINE),
        Contract("projections", "S04", ProjectionRow, ("det_id",)),
        Contract("observations", "S05", ObservationRow, ("obs_id",), geometry=_POINT),
        Contract("segments", "S07", SegmentRow, ("segment_id",), geometry=_LINE),
        Contract("segment_distress", "S08", SegmentDistressRow, ("segment_id",)),
        Contract("segment_drainage", "S09", SegmentDrainageRow, ("segment_id", "side")),
        Contract("forecast", "S10", ForecastRow, ("segment_id", "horizon_label")),
        Contract(
            "geometry_features", "S11", GeometryFeatureRow, ("feature_id",), geometry=_ANY_GEOM
        ),
        Contract("requirements", "S12", RequirementRow, ("req_id",)),
        Contract("findings", "S13", FindingRow, ("finding_id",)),
        Contract("interventions", "S14", InterventionRow, ("iv_id",)),
        Contract("interventions_monsoon", "S14", InterventionRow, ("iv_id",)),
        Contract("monsoon_readiness", "S10", MonsoonReadinessRow, ("segment_id",)),
        Contract("resurvey", "S18", ResurveyRow, ("stretch_id",)),
        Contract("plans", "S15", PlanRow, ("plan_id",)),
        Contract("frontier", "S15", FrontierRow, ("scenario", "budget_inr")),
        Contract("sensitivity", "S15", SensitivityRow, ("scenario", "assumption")),
    ]
}


def get_contract(name: str) -> Contract:
    try:
        return CONTRACTS[name]
    except KeyError as exc:
        raise ContractError(f"unknown artefact {name!r}") from exc


# --------------------------------------------------------------------------------------------
# Column derivation from the row model
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Column:
    name: str
    arrow_type: pa.DataType
    nullable: bool
    literal: tuple[str, ...] | None = None
    is_json: bool = False
    py_type: Any = None

    @property
    def type_label(self) -> str:
        if self.is_json:
            return "string (JSON)"
        if self.literal:
            return "string: " + " \\| ".join(self.literal)
        return str(self.arrow_type)


_PRIMITIVES: dict[Any, pa.DataType] = {
    str: pa.string(),
    int: pa.int64(),
    float: pa.float64(),
    bool: pa.bool_(),
    datetime: pa.timestamp("us", tz="UTC"),
}


def _analyse(tp: Any) -> tuple[pa.DataType, bool, tuple[str, ...] | None, bool]:
    """Return ``(arrow_type, nullable, literal_values, is_json)`` for a type annotation."""
    is_json = False
    if get_origin(tp) is Annotated:
        args = get_args(tp)
        is_json = "json" in args[1:]
        tp = args[0]
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        members = [a for a in get_args(tp) if a is not type(None)]
        if len(members) != 1:
            raise TypeError(f"unsupported union {tp!r}")
        arrow, _, literal, inner_json = _analyse(members[0])
        return arrow, True, literal, is_json or inner_json
    if origin is Literal:
        values = get_args(tp)
        if not all(isinstance(v, str) for v in values):
            raise TypeError("only string Literals are supported")
        return pa.string(), False, tuple(values), is_json
    if origin is list:
        inner, _, _, _ = _analyse(get_args(tp)[0])
        return pa.list_(inner), False, None, is_json
    if tp in _PRIMITIVES:
        return _PRIMITIVES[tp], False, None, is_json
    raise TypeError(f"unsupported column type {tp!r}")


@functools.cache
def columns(name: str) -> tuple[Column, ...]:
    """Data columns of an artefact (excluding the geometry column), in model order."""
    contract = get_contract(name)
    hints = typing.get_type_hints(contract.model, include_extras=True)
    out: list[Column] = []
    for field_name in contract.model.model_fields:
        arrow, nullable, literal, is_json = _analyse(hints[field_name])
        out.append(Column(field_name, arrow, nullable, literal, is_json, hints[field_name]))
    for k in contract.key:
        if k not in {c.name for c in out}:
            raise ContractError(f"{name}: key column {k!r} is not a column")
    return tuple(out)


def arrow_schema(name: str) -> pa.Schema:
    """Arrow schema of an artefact. Geo artefacts get a trailing WKB ``geometry`` column."""
    contract = get_contract(name)
    fields = [pa.field(c.name, c.arrow_type, nullable=c.nullable) for c in columns(name)]
    if contract.is_geo:
        fields.append(pa.field(GEOMETRY_COLUMN, pa.binary(), nullable=False))
    return pa.schema(fields)


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------
def _is_utc_aware(series: pd.Series[Any]) -> bool:
    dtype = series.dtype
    tz = getattr(dtype, "tz", None)
    return tz is not None and str(tz) in {"UTC", "utc", "UTC+00:00", "+00:00"}


def validate_frame(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Check ``df`` against the contract and return a normalised copy.

    The result has exactly the contract's columns (geometry last for geo artefacts), cast to the
    declared types. Raises ``ContractError`` with a precise message otherwise.
    """
    contract = get_contract(name)
    cols = columns(name)
    expected = [c.name for c in cols]
    for late in LATE_NULLABLE.get(
        name, ()
    ):  # a column added after older runs were written: those read as null
        if late not in df.columns:
            df = df.assign(**{late: None})
    actual = [str(c) for c in df.columns]
    geometry_present = GEOMETRY_COLUMN in actual
    data_actual = [c for c in actual if c != GEOMETRY_COLUMN]

    missing = [c for c in expected if c not in data_actual]
    extra = [c for c in data_actual if c not in expected]
    if missing:
        raise ContractError(f"{name}: missing columns {missing}")
    if extra:
        raise ContractError(f"{name}: unexpected columns {extra}")
    if contract.is_geo and not geometry_present:
        raise ContractError(f"{name}: missing geometry column {GEOMETRY_COLUMN!r}")
    if not contract.is_geo and geometry_present:
        raise ContractError(f"{name}: unexpected geometry column")

    data = pd.DataFrame(df[expected]).reset_index(drop=True)

    # Timestamps must be timezone-aware UTC (no silent assumption about naive times).
    for c in cols:
        if c.arrow_type == pa.timestamp("us", tz="UTC") and not _is_utc_aware(data[c.name]):
            nulls_only = bool(data[c.name].isna().all())
            if not nulls_only:
                raise ContractError(f"{name}.{c.name}: timestamps must be timezone-aware UTC")

    schema = pa.schema([pa.field(c.name, c.arrow_type, nullable=c.nullable) for c in cols])
    try:
        table = pa.Table.from_pandas(data, schema=schema, preserve_index=False, safe=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError) as exc:
        raise ContractError(f"{name}: type mismatch: {exc}") from exc

    for c in cols:
        col = table.column(c.name)
        if not c.nullable and col.null_count:
            raise ContractError(
                f"{name}.{c.name}: {col.null_count} null value(s) in a required column"
            )
        if c.literal is not None:
            values = {v for v in col.to_pylist() if v is not None}
            bad = values - set(c.literal)
            if bad:
                raise ContractError(
                    f"{name}.{c.name}: values {sorted(bad)} not in {list(c.literal)}"
                )

    if contract.key and len(data):
        dup = data.duplicated(subset=list(contract.key), keep=False)
        if dup.any():
            raise ContractError(
                f"{name}: duplicate key {list(contract.key)} in {int(dup.sum())} rows"
            )

    result = _table_to_frame(table, cols)

    if contract.is_geo:
        geom = df[GEOMETRY_COLUMN]
        if not isinstance(df, gpd.GeoDataFrame):
            raise ContractError(f"{name}: geo artefacts must be a GeoDataFrame")
        if df.crs is None or df.crs.to_epsg() != 4326:
            raise ContractError(f"{name}: geometry CRS must be {CRS_WGS84}, got {df.crs}")
        if geom.isna().any() or geom.is_empty.any():
            raise ContractError(f"{name}: null or empty geometries are not allowed")
        assert contract.geometry is not None
        bad_types = sorted(set(geom.geom_type) - set(contract.geometry))
        if bad_types:
            raise ContractError(
                f"{name}: geometry types {bad_types} not in {list(contract.geometry)}"
            )
        geo: pd.DataFrame = gpd.GeoDataFrame(
            result, geometry=gpd.GeoSeries(list(geom), crs=CRS_WGS84), crs=CRS_WGS84
        )
        return geo
    return result


def _table_to_frame(table: pa.Table, cols: tuple[Column, ...]) -> pd.DataFrame:
    frame: pd.DataFrame = table.to_pandas()
    for c in cols:
        if pa.types.is_integer(c.arrow_type) and c.nullable:
            frame[c.name] = frame[c.name].astype("Int64")
        elif pa.types.is_boolean(c.arrow_type) and c.nullable:
            frame[c.name] = frame[c.name].astype("boolean")
    return frame


def empty_frame(name: str) -> pd.DataFrame:
    """A valid, zero-row table for an artefact (stages that find nothing still write one)."""
    contract = get_contract(name)
    cols = columns(name)
    schema = pa.schema([pa.field(c.name, c.arrow_type, nullable=c.nullable) for c in cols])
    frame = _table_to_frame(schema.empty_table(), cols)
    if contract.is_geo:
        empty_geo: pd.DataFrame = gpd.GeoDataFrame(
            frame, geometry=gpd.GeoSeries([], crs=CRS_WGS84), crs=CRS_WGS84
        )
        return empty_geo
    return frame


def validate_rows(name: str, rows: list[dict[str, Any]]) -> list[Row]:
    """Row-level validation through the Pydantic model (for tests and small tables)."""
    model = get_contract(name).model
    return [model.model_validate(r) for r in rows]


# --------------------------------------------------------------------------------------------
# Documentation
# --------------------------------------------------------------------------------------------
def render_contracts_markdown() -> str:
    """Generate ``docs/contracts.md`` from the registry (kept in sync by a test)."""
    lines = [
        "# Artefact contracts",
        "",
        "Generated from `src/raasta/core/contracts.py` by `make docs-contracts`. Do not edit by hand.",
        "Column meaning follows PLAN.md §6; additions are recorded in `docs/decisions.md` (ADR-002).",
        "",
        "Conventions: geometry in EPSG:4326 (column `geometry`, GeoParquet); chainage in metres from the",
        "corridor start along the centreline; timestamps are timezone-aware UTC; JSON columns are strings.",
        "",
    ]
    for contract in CONTRACTS.values():
        lines.append(f"## `{contract.name}` (stage {contract.stage}, `{contract.filename}`)")
        lines.append("")
        if contract.description:
            lines.append(contract.description)
            lines.append("")
        key = ", ".join(f"`{k}`" for k in contract.key) or "none"
        lines.append(f"Key: {key}.")
        if contract.geometry:
            lines.append(f"Geometry: {', '.join(contract.geometry)}.")
        lines.append("")
        lines.append("| Column | Type | Nullable |")
        lines.append("|---|---|---|")
        for c in columns(contract.name):
            lines.append(f"| `{c.name}` | {c.type_label} | {'yes' if c.nullable else 'no'} |")
        if contract.geometry:
            lines.append("| `geometry` | WKB | no |")
        lines.append("")
    return "\n".join(lines)
