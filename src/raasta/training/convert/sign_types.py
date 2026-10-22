"""IRC sign type of a Mapillary traffic-sign value (map features and detections; the same naming as MTSD).

The 16 sign types are ``taxonomy.sign_types``. Generic ``other-sign`` values and complementary plates other than
chevrons have no type.
"""

from __future__ import annotations

import re

#: (pattern on the value, IRC sign type), first match wins.
SIGN_TYPE_RULES: tuple[tuple[str, str], ...] = (
    (r"^warning--hairpin-curve", "hairpin"),
    (r"^warning--(double-reverse-curve|double-curve|double-turn)", "reverse_bend"),
    (r"^warning--winding-road", "series_of_bends"),
    (r"^warning--curve-left", "curve_left"),
    (r"^warning--curve-right", "curve_right"),
    (r"^complementary--chevron", "chevron"),
    (r"^warning--(school-zone|children)", "school_ahead"),
    (r"^warning--junction-with-a-side-road", "side_road"),
    (r"^warning--crossroads", "cross_road"),
    (r"^warning--(t-roads|y-roads)", "t_junction"),
    (r"^warning--narrow-bridge", "narrow_bridge"),
    (r"^regulatory--maximum-speed-limit", "speed_limit"),
    (r"^warning--railroad", "level_crossing"),
    (r"^warning--", "other_warning"),
    (r"^regulatory--", "other_regulatory"),
    (r"^information--", "informatory"),
)


def sign_type_of(value: str) -> str | None:
    """IRC sign type of a Mapillary sign value, or ``None`` for generic signs and complementary plates."""
    for pattern, kind in SIGN_TYPE_RULES:
        if re.match(pattern, value):
            return kind
    return None
