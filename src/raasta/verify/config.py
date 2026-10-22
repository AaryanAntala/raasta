"""Settings of works verification and what each work type is checked against.

Values that the pipeline already decides (matching tolerance, coverage gate, camera range, barrier unit length,
pothole box size) are read from the pipeline config by ``VerifyConfig.from_config`` so the two never disagree.
The rest are this module's own and are PLACEHOLDERS until a re-survey with known works has been audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from raasta.core.config import Config

Kind = Literal["count", "condition", "length", "remaining", "surface", "drain", "unchecked"]


@dataclass(frozen=True)
class WorkType:
    """How one treatment code is verified."""

    kind: Kind
    cls: str | None = None  # detector class the check reads (None for surface, drain, unchecked)
    sign_type: str | None = None  # default sign type (chevrons)
    reason: str | None = None  # why an unchecked work cannot be checked


#: Treatment codes of ``configs/treatments.yaml`` and the check each one gets.
WORK_TYPES: dict[str, WorkType] = {
    "SIGN_INSTALL": WorkType("count", "traffic_sign"),
    "CHEVRON_SET": WorkType("count", "traffic_sign", sign_type="chevron"),
    "DELINEATOR_SET": WorkType("count", "delineator"),
    "SIGN_REPLACE": WorkType("condition", "traffic_sign"),
    "BARRIER_REPAIR": WorkType("condition", "crash_barrier"),
    "BARRIER_INSTALL": WorkType("length", "crash_barrier"),
    "MARKING_REPAINT": WorkType("remaining", "marking_faded"),
    "EDGE_REPAIR": WorkType("remaining", "edge_break"),
    "POTHOLE_PATCH": WorkType("remaining", "pothole"),
    "MICRO_SURF": WorkType("surface"),
    "RENEWAL_BC_30_40": WorkType("surface"),
    "INVESTIGATE_STRENGTHEN": WorkType("surface"),
    "DRAIN_CLEAR": WorkType("drain"),
    "CRACK_SEAL": WorkType(
        "unchecked",
        reason="Sealed cracks still look like cracks in photos, so crack sealing cannot be checked from a survey.",
    ),
}
UNKNOWN_WORK = WorkType("unchecked", reason="This item cannot be checked from road photos.")

#: Plain names for messages.
THING = {
    "traffic_sign": "sign",
    "delineator": "delineator",
    "crash_barrier": "crash barrier",
    "marking_faded": "faded marking",
    "edge_break": "edge break",
    "pothole": "pothole",
}

#: Units of the default catalogue (``configs/treatments.yaml``); used when no config is given.
DEFAULT_CATALOGUE: dict[str, tuple[str, str]] = {
    "CRACK_SEAL": ("m2", "Crack sealing of the cracked area"),
    "MICRO_SURF": ("m2", "Microsurfacing / slurry seal"),
    "POTHOLE_PATCH": ("m2", "Pothole patching"),
    "EDGE_REPAIR": ("m", "Edge break repair"),
    "RENEWAL_BC_30_40": ("m2", "Renewal with 30-40 mm bituminous concrete (NH, rating 2)"),
    "INVESTIGATE_STRENGTHEN": ("m2", "Detailed investigation and strengthening (rating 1)"),
    "SIGN_INSTALL": ("each", "Install missing sign"),
    "SIGN_REPLACE": ("each", "Replace damaged or faded sign"),
    "CHEVRON_SET": ("each", "Install chevron sign"),
    "DELINEATOR_SET": ("each", "Install roadway indicator (delineator)"),
    "MARKING_REPAINT": ("m", "Repaint faded markings (thermoplastic)"),
    "BARRIER_INSTALL": ("m", "Install W-beam crash barrier"),
    "BARRIER_REPAIR": ("m", "Repair damaged crash barrier"),
    "DRAIN_CLEAR": ("m", "Clear blocked side drain"),
}


def work_type(code: str) -> WorkType:
    return WORK_TYPES.get(code, UNKNOWN_WORK)


@dataclass(frozen=True)
class VerifyConfig:
    # -- from the pipeline config (S13 matching, S04 camera range, treatments quantities) ----------------
    tolerance_m: float = (
        15.0  # pipeline.matching.tolerance_m: an asset this far outside its window still counts
    )
    min_coverage: float = (
        0.6  # pipeline.matching.min_window_coverage: share of a window that must be imaged
    )
    z_min_m: float = 3.0  # pipeline.projection.z_min_m: nearest ground distance a camera sees
    z_max_m: float = 20.0  # pipeline.projection.z_max_m: furthest ground distance used
    barrier_unit_m: float = (
        4.0  # treatments.quantities.barrier_unit_length_m: one seen barrier is at least this long
    )
    default_pothole_box_m2: float = 0.36  # treatments.quantities.default_pothole_box_m2
    pothole_ellipse_factor: float = 0.7853981633974483  # pipeline.projection.pothole_ellipse_factor
    default_marking_piece_m: float = (
        2.0  # length of a faded marking whose length was not measured (as S14)
    )
    # -- this module's own (PLACEHOLDERS) -----------------------------------------------------------
    #: a work further than this from the other survey's centreline is not on the road that survey followed
    max_offset_m: float = 20.0
    #: barrier observations closer than this along the road are one continuous rail
    barrier_max_gap_m: float = 25.0
    #: a length work is done when this share of the claimed length (in the imaged part) is seen
    length_done_share: float = 0.8
    #: share of the earlier faded-marking length or pothole area that may remain for the work to count as done
    residual_share: dict[str, float] = field(
        default_factory=lambda: {"MARKING_REPAINT": 0.1, "EDGE_REPAIR": 0.1, "POTHOLE_PATCH": 0.0}
    )
    #: a removal work is not done when at least this share of the defect is still there (partly done in between)
    remaining_not_done_share: float = 0.9
    #: a new surface shows at most this much cracking (irc82 distress_findings.cracking_report_from_pct)
    clean_cracking_pct: float = 1.0
    #: chainage step used to decide whether two surveys follow the road in the same direction
    alignment_step_m: float = 25.0
    evidence_images: int = 3
    #: judge crack, pothole and marking works between surveys made with different cameras (off: a camera change
    #: moves every detected amount; on the NH-48 GoPro against dashcam test it read as works done everywhere)
    compare_across_cameras: bool = False
    #: treatment code -> (unit, description)
    catalogue: dict[str, tuple[str, str]] = field(default_factory=lambda: dict(DEFAULT_CATALOGUE))

    @classmethod
    def from_config(cls, cfg: Config, **overrides: object) -> VerifyConfig:
        p = cfg.pipeline
        q = cfg.treatments.quantities
        values: dict[str, object] = {
            "tolerance_m": float(p.matching.tolerance_m),
            "min_coverage": float(p.matching.min_window_coverage),
            "z_min_m": float(p.projection.z_min_m),
            "z_max_m": float(p.projection.z_max_m),
            "barrier_unit_m": float(q.barrier_unit_length_m.value),
            "default_pothole_box_m2": float(q.default_pothole_box_m2.value),
            "pothole_ellipse_factor": float(p.projection.pothole_ellipse_factor),
            "clean_cracking_pct": float(cfg.irc82.distress_findings.cracking_report_from_pct.value),
            "catalogue": {t.code: (t.unit, t.description) for t in cfg.treatments.treatments},
        }
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]
