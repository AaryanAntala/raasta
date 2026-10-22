"""Typed configuration for the Raasta pipeline (PLAN §0 rule 2, §5.2.6, §5.4).

Every number with engineering meaning is a ``Sourced`` value: it carries a ``source`` (document,
clause or table) and a ``status`` (``verified`` or ``provisional``). Those two fields are
**internal engineering metadata**: they live in configs, manifests and docs, and must never reach
the API, the UI or an export. ``strip_internal`` removes them.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

T = TypeVar("T")

INTERNAL_KEYS: frozenset[str] = frozenset({"source", "status", "rule_status", "licence_tier"})
Status = Literal["verified", "provisional"]
LicenceTier = Literal["poc", "production"]
AssetType = Literal["traffic_sign", "crash_barrier", "delineator", "marking"]


class ConfigError(Exception):
    """Raised when a config file is missing, malformed or fails validation."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Sourced(_Strict, Generic[T]):
    """A value plus where it came from and whether it has been checked against the source."""

    value: T
    source: str = Field(min_length=3)
    status: Status


# --------------------------------------------------------------------------------------------
# pipeline.yaml
# --------------------------------------------------------------------------------------------
class CameraHeight(_Strict):
    lo_m: Sourced[float]
    nominal_m: Sourced[float]
    hi_m: Sourced[float]

    @model_validator(mode="after")
    def _ordered(self) -> CameraHeight:
        if not (self.lo_m.value <= self.nominal_m.value <= self.hi_m.value):
            raise ValueError("camera height must satisfy lo <= nominal <= hi")
        return self


class ProjectionCfg(_Strict):
    z_min_m: float = Field(gt=0)
    z_max_m: float = Field(gt=0)
    z_max_asset_m: float = Field(gt=0)
    camera_height: CameraHeight
    lane_width_nominal_m: Sourced[float]
    lane_width_ratio_ok: tuple[float, float]
    default_hfov_deg: Sourced[float]
    sign_panel_width_m: Sourced[float]
    sign_panel_width_range_m: tuple[float, float]
    pothole_ellipse_factor: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _range(self) -> ProjectionCfg:
        if self.z_min_m >= self.z_max_m:
            raise ValueError("z_min_m must be < z_max_m")
        return self


class DedupCfg(_Strict):
    distress_eps_m: float = Field(gt=0)
    asset_eps_m: float = Field(gt=0)
    min_samples: int = Field(ge=1)


class MatchingCfg(_Strict):
    tolerance_m: float = Field(ge=0)
    min_window_coverage: float = Field(gt=0, le=1)


class GeometryCfg(_Strict):
    curve_radius_max_m: Sourced[float]
    curvature_window_m: tuple[float, float]
    resample_step_m: float = Field(gt=0)
    superelevation_e: Sourced[float]
    side_friction_f: Sourced[float]
    design_speed_kmh: dict[str, Sourced[float]]
    school_buffer_m: Sourced[float]
    water_clear_zone_m: Sourced[float]


class OsmCfg(_Strict):
    """OpenStreetMap corridor extraction (PLAN §8.1; task B1)."""

    endpoints: list[str] = Field(min_length=1)
    timeout_s: int = Field(gt=0)
    bbox_margin_deg: float = Field(gt=0)
    snap_max_m: float = Field(gt=0)
    school_search_m: float = Field(gt=0)
    water_search_m: float = Field(gt=0)
    level_crossing_snap_m: float = Field(gt=0)
    junction_merge_m: float = Field(ge=0)
    skip_junction_highways: list[str]
    #: OSM classes of a non-link arm that make an at-grade junction needing a warning sign (ADR-017)
    signed_junction_highways: list[str]
    skip_service_types: list[str]
    highway_class_map: dict[str, str]
    lane_width_m: Sourced[float]
    default_lanes: Sourced[float]


class ScoringCfg(_Strict):
    """Corridor selection criteria (PLAN §4.2, §8.1; task B3)."""

    bin_m: float = Field(gt=0)
    image_distance_m: float = Field(gt=0)
    min_covered_frac: float = Field(gt=0, le=1)
    target_lengths_km: list[float] = Field(min_length=1)
    curve_radius_m: float = Field(gt=0)
    min_curves: int = Field(ge=0)
    min_junctions: int = Field(ge=0)
    min_water_or_bridges: int = Field(ge=0)
    buffer_deg: float = Field(gt=0)
    tile_deg: float = Field(gt=0)


class QcCfg(_Strict):
    min_blur_laplacian_var: float = Field(ge=0)
    max_snap_distance_m: float = Field(gt=0)
    max_heading_delta_deg: float = Field(gt=0)
    min_capture_year: int
    reject_camera_types: list[str]
    night_luminance_max: Sourced[float]
    utc_offset_hours: float
    day_hours_local: tuple[float, float]
    max_tries_per_bin: int = Field(ge=1)


class ResurveyCfg(_Strict):
    merge_gap_m: float = Field(ge=0)


class GroupBudget(_Strict):
    stages: list[str] = Field(min_length=1)
    budget_s: float = Field(gt=0)


class PerfBudgets(_Strict):
    """Wall-time budgets from PLAN §7 (checked by ``raasta perf``)."""

    stage_s: dict[str, float]
    groups: dict[str, GroupBudget]


class PlanningCfg(_Strict):
    """Budget optimiser settings (PLAN §8.10)."""

    frontier_points: int = Field(ge=3)
    stored_budget_fractions: list[float]
    sensitivity_fraction: float = Field(gt=0, le=1)
    lam_safety: float = Field(ge=0)
    min_benefit_cost_ratio: float = Field(ge=0)
    time_limit_s: float = Field(gt=0)


class PipelineConfig(_Strict):
    seed: int
    segment_length_m: float = Field(gt=0)
    frame_bin_m: float = Field(gt=0)
    coverage_min_frac: float = Field(gt=0, le=1)
    max_image_age_years: float = Field(gt=0)
    as_of_date: str | None = None
    qc: QcCfg
    projection: ProjectionCfg
    dedup: DedupCfg
    matching: MatchingCfg
    geometry: GeometryCfg
    osm: OsmCfg
    scoring: ScoringCfg
    resurvey: ResurveyCfg
    perf_budgets: PerfBudgets
    planning: PlanningCfg
    strip_colours: dict[str, str]


# --------------------------------------------------------------------------------------------
# taxonomy.yaml
# --------------------------------------------------------------------------------------------
class DatasetClassMap(_Strict):
    model: Literal["A", "B", "drop"]
    cls: str | None = None


class DatasetEntry(_Strict):
    """A public dataset converted by ``training/convert`` (explicit class map, licence, tier)."""

    source: str
    licence: str
    licence_tier: LicenceTier
    note: str = ""
    class_map: dict[str, DatasetClassMap]


class ModelClasses(_Strict):
    classes: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> ModelClasses:
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("duplicate class names")
        return self

    def ids(self) -> dict[str, int]:
        """Class name -> contiguous id (position in the list)."""
        return {name: i for i, name in enumerate(self.classes)}


class TaxonomyConfig(_Strict):
    model_a: ModelClasses
    model_b: ModelClasses
    irc82_parameter: dict[str, str | None]
    pilot_grade: list[str]
    sign_types: list[str]
    sign_condition: list[str]
    barrier_condition: list[str]
    drainage_labels: list[str]
    rdd2022: dict[str, DatasetClassMap]
    datasets: dict[str, DatasetEntry] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> TaxonomyConfig:
        known_a = set(self.model_a.classes)
        if set(self.irc82_parameter) != known_a:
            raise ValueError("irc82_parameter must list exactly the model_a classes")
        if not set(self.pilot_grade) <= known_a:
            raise ValueError("pilot_grade must be a subset of model_a classes")
        for code, m in self.rdd2022.items():
            if m.model == "A" and m.cls not in known_a:
                raise ValueError(f"rdd2022 {code} maps to unknown model_a class {m.cls}")
            if m.model == "B" and m.cls not in set(self.model_b.classes):
                raise ValueError(f"rdd2022 {code} maps to unknown model_b class {m.cls}")
        for name, entry in self.datasets.items():
            for code, m in entry.class_map.items():
                valid = {"A": known_a, "B": set(self.model_b.classes)}.get(m.model)
                if valid is not None and m.cls not in valid:
                    raise ValueError(f"dataset {name}: {code} maps to unknown class {m.cls!r}")
        return self


# --------------------------------------------------------------------------------------------
# models.yaml
# --------------------------------------------------------------------------------------------
class ModelEntry(_Strict):
    task: Literal["detect", "classify"]
    #: rfdetr: RF-DETR detector (Apache 2.0); dinov2: DINOv2 crop classifier (Apache 2.0). Both run as ONNX.
    backend: Literal["rfdetr", "dinov2"]
    #: native PyTorch weights the ONNX file was exported from, recorded for provenance (not loaded by the app)
    weights: str | None = None
    sha256: str | None = None
    #: the ONNX export the app runs, under data/weights/
    onnx_weights: str | None = None
    onnx_sha256: str | None = None
    labels: list[str] | None = None
    default_conf: float = Field(ge=0, le=1)
    class_conf: dict[str, float] = Field(default_factory=dict)
    recall_target: dict[str, float] = Field(default_factory=dict)
    licence_tier: LicenceTier
    #: classes in the class list that were never in the training data (never reported absent)
    untrained_classes: list[str] = Field(default_factory=list)
    #: widest allowed box (width / height) per class; wider boxes are dropped (shop boards, gantries, text strips)
    max_aspect: dict[str, float] = Field(default_factory=dict)
    #: whole frame, or native-resolution tiles of the road band (corridor camera geometry)
    inference: Literal["full", "band"] = "full"
    #: square input size of the ONNX export (checked against the file when it is loaded)
    imgsz: int = Field(default=640, gt=0)
    max_det: int = Field(default=300, gt=0)

    @model_validator(mode="after")
    def _backend_fits_task(self) -> ModelEntry:
        if (self.backend, self.task) not in {("rfdetr", "detect"), ("dinov2", "classify")}:
            raise ValueError(f"backend {self.backend} cannot serve {self.task} models")
        if self.onnx_weights and not self.onnx_sha256:
            raise ValueError(f"{self.onnx_weights}: onnx_sha256 is required with onnx_weights")
        return self


class SupplementEntry(ModelEntry):
    """A detector for a few classes of Model A or B, trained on a dataset that labels exactly those (ADR-017).
    Its boxes are reported as the parent model's and replace the parent's own boxes of those classes."""

    adds_to: Literal["A", "B"]
    classes: list[str] = Field(min_length=1)
    # imagery kinds this detector is not used on (its boxes dropped, its classes not assessable there), set where
    # a field audit showed it failing on that kind of camera
    skip_imagery: list[str] = Field(default_factory=list)
    #: all outputs of the weights, in order, when they exceed ``classes`` (outputs not in ``classes`` are dropped)
    model_classes: list[str] | None = None

    def off_classes(self, imagery: str | None) -> set[str]:
        """Classes this supplement does not report for the imagery kind."""
        return set(self.classes) if imagery in self.skip_imagery else set(self.untrained_classes)


class VehicleMask(_Strict):
    """A COCO detector whose vehicle boxes remove damage and sign boxes lying on vehicles (ADR-017): RF-DETR with its
    released COCO weights, as ONNX."""

    backend: Literal["rfdetr"] = "rfdetr"
    weights: str | None = None  # the released PyTorch weights (provenance)
    sha256: str | None = None
    onnx_weights: str
    onnx_sha256: str
    licence_tier: LicenceTier
    imgsz: int = Field(gt=0)
    classes: list[str] = Field(min_length=1)  # COCO class names that count as vehicles
    conf: float = Field(default=0.4, ge=0, le=1)
    #: share of a detection box's area inside one vehicle box from which the detection is dropped
    min_inside: float = Field(default=0.6, gt=0, le=1)
    roles: list[Literal["A", "B"]] = ["A", "B"]


class BlurModel(_Strict):
    """One EgoBlur Gen2 TorchScript file and the score above which its boxes are blurred."""

    weights: str  # under data/weights/
    sha256: str
    conf: float = Field(ge=0, le=1)


class BlurConfig(_Strict):
    """Face and licence-plate blur with Meta's EgoBlur Gen2 (``models/egoblur.py``)."""

    engine: Literal["egoblur_gen2"]
    licence_tier: LicenceTier
    face: BlurModel
    plate: BlurModel
    nms_iou: float = Field(default=0.5, gt=0, le=1)  # Meta's demo default
    resize: int = Field(
        default=1200, gt=0
    )  # short side, capped on the long side (Meta's Gen2 resize)


class ModelsConfig(_Strict):
    registry: dict[Literal["A", "B", "C", "D", "E"], ModelEntry]
    supplements: dict[str, SupplementEntry] = Field(default_factory=dict)
    vehicle_mask: VehicleMask | None = None
    blur: BlurConfig

    @model_validator(mode="after")
    def _all_roles(self) -> ModelsConfig:
        if set(self.registry) != {"A", "B", "C", "D", "E"}:
            raise ValueError("models.registry must define roles A, B, C, D and E")
        if set(self.supplements) & set(self.registry):
            raise ValueError("a supplement cannot be named like a registry role")
        covered: dict[str, str] = {}
        for name, sup in self.supplements.items():
            if sup.task != "detect":
                raise ValueError(f"supplement {name} must be a detector")
            for c in sup.classes:
                if c in covered:
                    raise ValueError(f"class {c} is covered by supplements {covered[c]} and {name}")
                covered[c] = name
        return self


# --------------------------------------------------------------------------------------------
# irc82.yaml
# --------------------------------------------------------------------------------------------
IRC_PARAMS: tuple[str, ...] = (
    "cracking",
    "ravelling",
    "potholes",
    "shoving",
    "patching",
    "settlement",
    "rut_depth",
)


class DistressParam(_Strict):
    poor_above: Sourced[float]
    good_below: Sourced[float]
    weight: Sourced[float]
    unit: Literal["%", "mm"]
    observable_from_imagery: bool

    @model_validator(mode="after")
    def _ordered(self) -> DistressParam:
        if self.good_below.value >= self.poor_above.value:
            raise ValueError("good_below must be < poor_above")
        if self.weight.value <= 0:
            raise ValueError("weight must be > 0")
        return self


class RatingBands(_Strict):
    poor_max: Sourced[float]
    fair_max: Sourced[float]
    good_max: Sourced[float]

    @model_validator(mode="after")
    def _ordered(self) -> RatingBands:
        if not (self.poor_max.value < self.fair_max.value < self.good_max.value):
            raise ValueError("bands must satisfy poor_max < fair_max < good_max")
        return self


class DistressFindingsCfg(_Strict):
    #: segments with measured cracking below this share of their area are not listed as findings
    cracking_report_from_pct: Sourced[float]


class Irc82Config(_Strict):
    highway: dict[str, DistressParam]
    bands: RatingBands
    preventive_before_rating: Sourced[float]
    distress_findings: DistressFindingsCfg

    @model_validator(mode="after")
    def _params(self) -> Irc82Config:
        if set(self.highway) != set(IRC_PARAMS):
            raise ValueError(f"highway table must define exactly {IRC_PARAMS}")
        return self


# --------------------------------------------------------------------------------------------
# forecast.yaml
# --------------------------------------------------------------------------------------------
class Hdm4Cfg(_Strict):
    ica_a0: Sourced[float]
    ica_a1: Sourced[float]
    ica_a2: Sourced[float]
    aca_c0: Sourced[float]
    aca_exp: Sourced[float]
    irv_a: Sourced[float]
    irv_b: Sourced[float]
    arv_c0: Sourced[float]
    arv_c1: Sourced[float]
    arv_exp: Sourced[float]
    wet_dry_a: Sourced[float]
    wet_dry_b: Sourced[float]
    wet_dry_c: Sourced[float]
    drainage_beta: Sourced[float]


class LogNormalPrior(_Strict):
    mu: Sourced[float]
    sigma: Sourced[float]


class UniformPrior(_Strict):
    lo: Sourced[float]
    hi: Sourced[float]

    @model_validator(mode="after")
    def _ordered(self) -> UniformPrior:
        if self.lo.value > self.hi.value:
            raise ValueError("lo must be <= hi")
        return self


class MonsoonCfg(_Strict):
    onset_month: int = Field(ge=1, le=12)
    end_month: int = Field(ge=1, le=12)
    works_lead_months: int = Field(ge=0)
    blocked_drain_must_do: bool = True
    monthly_rainfall_weights: Sourced[list[float]]

    @model_validator(mode="after")
    def _weights(self) -> MonsoonCfg:
        w = self.monthly_rainfall_weights.value
        if len(w) != 12 or any(x < 0 for x in w) or abs(sum(w) - 1.0) > 1e-6:
            raise ValueError("monthly_rainfall_weights must be 12 non-negative values summing to 1")
        return self


class ForecastConfig(_Strict):
    draws: int = Field(ge=10)
    horizons_months: list[int]
    hdm4: Hdm4Cfg
    calibration_factors: dict[str, LogNormalPrior]
    snp_prior: dict[str, UniformPrior]
    ye4_prior: dict[str, UniformPrior]
    yax_prior: dict[str, UniformPrior]
    mmp_fallback_mm_per_month: Sourced[float]
    drainage_df: dict[str, Sourced[float]]
    pothole_model: dict[str, Sourced[float]]
    at_risk_p: float = Field(gt=0, le=1)
    monsoon: MonsoonCfg
    hotspot_p: float = Field(gt=0, le=1)


# --------------------------------------------------------------------------------------------
# treatments.yaml, costs_sor.yaml, safety.yaml
# --------------------------------------------------------------------------------------------
class Treatment(_Strict):
    code: str
    description: str
    scope: Literal["pavement", "asset", "drain"]
    unit: Literal["m2", "m", "each"]
    cost_item: str
    group: str | None = None
    effects: dict[str, Sourced[float]] = Field(default_factory=dict)
    citation: str


class PolicyCfg(_Strict):
    """Planning policy (PLAN §8.9): which items the optimiser must include."""

    must_do_potholes_pct: Sourced[float]
    must_do_critical_findings: Sourced[bool]


class QuantityCfg(_Strict):
    """Quantity assumptions used to turn findings into works quantities."""

    barrier_unit_length_m: Sourced[float]
    default_pothole_box_m2: Sourced[float]
    min_exposure_length_m: Sourced[float]


class TreatmentsConfig(_Strict):
    policy: PolicyCfg
    quantities: QuantityCfg
    treatments: list[Treatment]

    @model_validator(mode="after")
    def _unique(self) -> TreatmentsConfig:
        codes = [t.code for t in self.treatments]
        if len(set(codes)) != len(codes):
            raise ValueError("duplicate treatment codes")
        return self


class CostItem(_Strict):
    description: str
    unit: Literal["m2", "m", "each"]
    rate_inr: Sourced[float]
    sor_item: str | None = None


class CostsConfig(_Strict):
    edition: str
    items: dict[str, CostItem]


class Cmf(_Strict):
    central: Sourced[float]
    lo: float
    hi: float

    @model_validator(mode="after")
    def _ordered(self) -> Cmf:
        if not (self.lo <= self.central.value <= self.hi):
            raise ValueError("CMF must satisfy lo <= central <= hi")
        return self


class SafetyConfig(_Strict):
    fatal_share_of_fsi: Sourced[float]
    degraded_effect_loss: Sourced[float]
    cmf_key: dict[str, str]
    vsl_multiplier: Sourced[float]
    vsl_multiplier_range: tuple[float, float]
    gdp_per_capita_inr: Sourced[float]
    serious_injury_fraction: Sourced[float]
    baseline_fsi_per_km_year: Sourced[float]
    risk_multipliers: dict[str, Sourced[float]]
    cmf: dict[str, Cmf]
    horizon_months: int = Field(gt=0)


# --------------------------------------------------------------------------------------------
# rules/*.yaml
# --------------------------------------------------------------------------------------------
class RuleTrigger(_Strict):
    feature: Literal[
        "curve",
        "reverse_bend",
        "school",
        "junction",
        "level_crossing",
        "bridge",
        "water",
        "embankment",
        "segment",
    ]
    where: str | None = None


class RuleWindow(_Strict):
    reference: Literal["feature_start", "feature_end", "feature_centre", "feature_extent"]
    from_m: str
    to_m: str


class RuleRequirement(_Strict):
    asset: AssetType
    sign_type: str | None = None
    side: Literal["left", "right", "outside_of_curve", "both", "any"]
    window: RuleWindow
    both_approaches: bool = False
    spacing: str | None = None


class Rule(_Strict):
    id: str = Field(pattern=r"^[A-Z][A-Z0-9_]+$")
    enabled: bool = True
    trigger: RuleTrigger
    require: list[RuleRequirement] = Field(min_length=1)
    criticality: Literal["critical", "major", "advisory"]
    citation: str = Field(min_length=3)
    status: Status


class Warrants(_Strict):
    curve_speed_diff_kmh: Sourced[float]
    reverse_bend_max_tangent_m_plain: Sourced[float]
    reverse_bend_max_tangent_m_hills: Sourced[float]
    level_crossing_second_sign_m: tuple[Sourced[float], Sourced[float]]


class SitingRow(_Strict):
    speed_max_kmh: float | None
    distance_min_m: Sourced[float]
    distance_max_m: Sourced[float]
    sign_size_mm: int


class ChevronRow(_Strict):
    radius_m: float
    on_curve_m: Sourced[float]
    before_curve_m: Sourced[float]


class DelineatorSpacing(_Strict):
    """Spacing of roadway indicators on a curve: clamp(ratio * radius, min_m, max_m)."""

    ratio: Sourced[float]
    min_m: Sourced[float]
    max_m: Sourced[float]


class RuleTables(_Strict):
    warrants: Warrants
    delineator_spacing: DelineatorSpacing
    siting_distance: list[SitingRow]
    chevron_spacing: list[ChevronRow]

    @model_validator(mode="after")
    def _sorted(self) -> RuleTables:
        radii = [r.radius_m for r in self.chevron_spacing]
        if radii != sorted(radii):
            raise ValueError("chevron_spacing must be sorted by radius")
        return self


class RulesConfig(_Strict):
    rules: list[Rule]
    tables: RuleTables

    @model_validator(mode="after")
    def _unique(self) -> RulesConfig:
        ids = [r.id for r in self.rules]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate rule ids")
        return self


# --------------------------------------------------------------------------------------------
# corridors/*.yaml
# --------------------------------------------------------------------------------------------
class OsmRef(_Strict):
    ref: str | None = None
    way_ids: list[int] = Field(default_factory=list)
    start_lonlat: tuple[float, float] | None = None
    end_lonlat: tuple[float, float] | None = None


class Holdout(_Strict):
    ch_start_m: float
    ch_end_m: float

    @model_validator(mode="after")
    def _ordered(self) -> Holdout:
        if self.ch_start_m >= self.ch_end_m:
            raise ValueError("holdout start must be < end")
        return self


class CameraGeometry(_Strict):
    """Measured camera geometry of a corridor's imagery (one camera on one car).

    Pixel values refer to ``frame_size`` and are scaled for other sizes. ``bonnet`` is a polyline of the top edge
    of the car's bonnet; boxes centred below it are dropped. ``horizon_row`` is the road's vanishing row;
    ``horizon_sd_px`` widens the extent bounds (road grade moves the horizon from frame to frame).
    """

    frame_size: tuple[int, int] = (1920, 1080)
    horizon_row: float | None = None
    horizon_sd_px: float = Field(default=0.0, ge=0)
    bonnet: list[tuple[float, float]] = Field(default_factory=list)
    source: str = ""


class Corridor(_Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    imagery: Literal["fixture", "mapillary", "video_gpx"]
    road_category: Literal["highway"] = "highway"
    highway_class: str
    direction: Literal["forward", "reverse"] = "forward"
    buffer_m: float = Field(default=30.0, gt=0)
    osm: OsmRef | None = None
    holdout: Holdout | None = None
    as_of_date: str | None = None
    camera: CameraGeometry | None = None
    #: frames a distress object (crack, pothole) must appear in to become an observation; assets are exempt because
    #: signs are placed by apparent size and two views of one sign can fall further apart than the merge distance
    min_views_distress: int = Field(default=1, ge=1)
    #: credit line for imagery that is not Mapillary's (licences such as CC BY require it), shown with the corridor
    imagery_credit: str | None = None
    #: "night" for a corridor surveyed in the dark: pavement distress cannot be judged from such frames, so those
    #: parameters are not assessed (never counted as 0 %), and only assets lit by headlights are checked
    lighting: Literal["day", "night"] = "day"


# --------------------------------------------------------------------------------------------
# aggregate
# --------------------------------------------------------------------------------------------
SECTION_NAMES: tuple[str, ...] = (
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
)


class Config(_Strict):
    pipeline: PipelineConfig
    taxonomy: TaxonomyConfig
    models: ModelsConfig
    irc82: Irc82Config
    forecast: ForecastConfig
    treatments: TreatmentsConfig
    costs: CostsConfig
    safety: SafetyConfig
    rules: RulesConfig
    corridors: dict[str, Corridor]

    @model_validator(mode="after")
    def _cross_references(self) -> Config:
        cost_keys = set(self.costs.items)
        for t in self.treatments.treatments:
            if t.cost_item not in cost_keys:
                raise ValueError(f"treatment {t.code} references unknown cost item {t.cost_item}")
            if self.costs.items[t.cost_item].unit != t.unit:
                raise ValueError(
                    f"treatment {t.code} unit {t.unit} differs from its cost item unit"
                )
        for rule, key in self.safety.cmf_key.items():
            if key not in self.safety.cmf:
                raise ValueError(f"safety.cmf_key {rule} references unknown CMF {key}")
        parents = {"A": self.taxonomy.model_a.classes, "B": self.taxonomy.model_b.classes}
        for name, sup in self.models.supplements.items():
            unknown = set(sup.classes) - set(parents[sup.adds_to])
            if unknown:
                raise ValueError(
                    f"supplement {name} has classes {sorted(unknown)} that Model {sup.adds_to} does not have"
                )
        for cid, cor in self.corridors.items():
            if cid != cor.id:
                raise ValueError(f"corridor file name {cid} does not match id {cor.id}")
        return self

    def plain(self) -> dict[str, Any]:
        """The whole config as plain data with all internal metadata removed."""
        return strip_internal(self.model_dump(mode="python"))  # type: ignore[no-any-return]

    def section_hash(self, name: str) -> str:
        """Stable hash of one section, used as part of a stage's cache key (task A4)."""
        if name not in SECTION_NAMES:
            raise KeyError(f"unknown config section {name!r}")
        section = getattr(self, name)
        if isinstance(section, dict):
            payload: Any = {k: v.model_dump(mode="json") for k, v in sorted(section.items())}
        else:
            payload = section.model_dump(mode="json")
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def section_hashes(self) -> dict[str, str]:
        return {name: self.section_hash(name) for name in SECTION_NAMES}


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def strip_internal(obj: Any) -> Any:
    """Recursively remove internal metadata (see ``INTERNAL_KEYS``).

    ``Sourced`` values collapse to their plain value, so served or exported data never carries
    ``source`` / ``status`` / ``rule_status`` / ``licence_tier``.
    """
    if isinstance(obj, Sourced):
        return strip_internal(obj.value)
    if isinstance(obj, BaseModel):
        return strip_internal(obj.model_dump(mode="python"))
    if isinstance(obj, Mapping):
        if set(obj) == {"value", "source", "status"}:
            return strip_internal(obj["value"])
        return {k: strip_internal(v) for k, v in obj.items() if k not in INTERNAL_KEYS}
    if isinstance(obj, (list, tuple)):
        return [strip_internal(v) for v in obj]
    return obj


def contains_internal_keys(obj: Any) -> bool:
    """True if any mapping inside ``obj`` still has an internal key (used by serving tests)."""
    if isinstance(obj, Mapping):
        return any(k in INTERNAL_KEYS for k in obj) or any(
            contains_internal_keys(v) for v in obj.values()
        )
    if isinstance(obj, (list, tuple)):
        return any(contains_internal_keys(v) for v in obj)
    return False


def walk_status(obj: Any, path: str = "") -> Iterator[tuple[str, str, str]]:
    """Yield ``(path, status, source)`` for every ``Sourced`` value and every ``Rule``."""
    if isinstance(obj, Sourced):
        yield path, obj.status, obj.source
        yield from walk_status(obj.value, path)
    elif isinstance(obj, Rule):
        yield path, obj.status, obj.citation
    elif isinstance(obj, BaseModel):
        for name in type(obj).model_fields:
            sub = f"{path}.{name}" if path else name
            yield from walk_status(getattr(obj, name), sub)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield from walk_status(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from walk_status(v, f"{path}[{i}]")


def provisional_items(cfg: Config) -> list[tuple[str, str]]:
    """``(path, source)`` for every still-provisional value: the verification backlog."""
    return [(p, s) for p, st, s in walk_status(cfg) if st == "provisional"]


def default_config_dir() -> Path:
    env = os.environ.get("RAASTA_CONFIG_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "configs"


def _read_yaml(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"missing config file: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc


def load_config(config_dir: Path | None = None, extra_corridor_dir: Path | None = None) -> Config:
    """Load and validate every config file under ``config_dir`` (default: ``configs/``).

    ``extra_corridor_dir``: corridors created at run time (uploaded videos, ``<data dir>/corridors``; ADR-018).
    They may not reuse the id of a configured corridor."""
    root = config_dir or default_config_dir()
    if not root.is_dir():
        raise ConfigError(f"config directory not found: {root}")

    def section(name: str) -> Any:
        return _read_yaml(root / f"{name}.yaml")

    rules_dir = root / "rules"
    rules: list[Any] = []
    tables: Any = None
    for f in sorted(rules_dir.glob("*.yaml")) if rules_dir.is_dir() else []:
        data = _read_yaml(f)
        if "rules" in data:
            rules.extend(data["rules"])
        if "tables" in data:
            tables = data["tables"]
    if tables is None:
        raise ConfigError(f"no rule tables found under {rules_dir}")

    corridors: dict[str, Any] = {}
    cor_dir = root / "corridors"
    for f in sorted(cor_dir.glob("*.yaml")) if cor_dir.is_dir() else []:
        if f.stem == "candidates":
            continue  # scoring candidates (task B3) are not runnable corridors
        corridors[f.stem] = _read_yaml(f)
    if extra_corridor_dir is not None and extra_corridor_dir.is_dir():
        for f in sorted(extra_corridor_dir.glob("*.yaml")):
            if f.stem in corridors:
                raise ConfigError(
                    f"corridor {f.stem} in {extra_corridor_dir} clashes with a configured corridor"
                )
            corridors[f.stem] = _read_yaml(f)

    raw = {
        "pipeline": section("pipeline"),
        "taxonomy": section("taxonomy"),
        "models": section("models"),
        "irc82": section("irc82"),
        "forecast": section("forecast"),
        "treatments": section("treatments"),
        "costs": section("costs_sor"),
        "safety": section("safety"),
        "rules": {"rules": rules, "tables": tables},
        "corridors": corridors,
    }
    try:
        return Config.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"config validation failed under {root}:\n{exc}") from exc
