"""Settings of the tunnel checks. PLACEHOLDER values, to be reviewed on real tunnel images."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TunnelConfig:
    # -- is the image inside a tunnel (daylight only) ------------------------------------------------
    ceiling_band_spherical: float = (
        0.12  # share of the image height that looks straight up in a 360° image
    )
    ceiling_band_perspective: float = 0.20
    ceiling_max_luminance: float = 95.0  # a ceiling is darker than daylight sky ...
    ceiling_max_colour: float = 40.0  # ... and grey
    day_hours: tuple[float, float] = (7.0, 17.5)  # local solar time; at night the sky is dark too
    # -- spots that are lights -----------------------------------------------------------------------
    spot_min_luminance: float = 200.0  # 0-255
    spot_percentile: float = 99.5  # and within the image's brightest 0.5 %
    spot_min_area: int = 3  # pixels
    spot_max_area_share: float = 0.002  # larger bright areas are daylight at a portal, not a lamp
    spot_min_fill: float = 0.35  # share of its bounding box a spot fills (a lamp is compact)
    min_elevation_deg: float = (
        1.0  # lights are above the camera; below are headlights and reflections
    )
    # -- lamps from the trained detector (chosen on half the test tunnels, checked on the other half) ---
    lamp_min_score: float = 0.175  # the detector is unsure on tunnel images; its scores run low
    lamp_core_min_px: int = (
        3  # a lit lamp has this many pixels at spot_min_luminance or above in its box
    )
    lamp_merge_px: float = 10.0  # boxes whose brightest pixels are this close are one lamp
    # -- rows and gaps without the camera's pose (gaps.py) --------------------------------------------
    row_plane_tol_deg: float = (
        0.3  # a lamp is on a row's great circle within 3 sigma plus this (lens distortion)
    )
    gap_cost: float = 9.0  # chi-squared a gap must explain before one is called (3 sigma); its size is then fitted
    #: lamps are above the camera's eye level: lights lower than this share of the image height (emergency cabinets,
    #: reflectors, headlights) are left out of rows. Allows a camera tilted about 10 degrees either way.
    row_max_v_perspective: float = 0.75  # the horizon of a camera tilted 10 degrees up, focal 0.85
    row_max_v_spherical: float = 0.6
    gap_step_precision: float = 0.15  # a step is judged when known to this share of the spacing
    row_max_fit: float = 9.0  # chi-squared per step above this: not a straight, evenly spaced row
    # -- combining photos along a drive (drive.py) ----------------------------------------------------
    drive_min_calls: int = (
        2  # photos that must call a lamp missing at one place before it is reported
    )
    drive_min_share: float = 0.5  # and this share of the photos that measured that place
    drive_merge: float = 0.5  # calls within this share of the lamp spacing are the same lamp
    drive_min_move_m: float = 0.5  # photo pairs closer than this give no scale
    drive_vanish_window: int = 10  # photos either side whose vanishing directions are pooled
    #: a row's plane must hold the drive's vanishing direction this closely to use it
    vanish_plane_tol_deg: float = 2.0
    # -- rows and gaps -------------------------------------------------------------------------------
    min_lights: int = 4
    min_row_lights: int = 4
    row_key_tol: float = 0.15  # lights whose row keys (L/H) differ less than this share a row
    centroid_px: float = 0.5  # how precisely a spot's centre is found, in pixels
    #: a gap is judged only between lights whose positions are known to this share of the row's spacing (far
    #: lights crowd together in the image, so a pixel there is many metres of tunnel)
    gap_precision: float = 0.15
    gap_factor: float = 1.7  # a step this many times the usual spacing has a light missing in it
    glare_margin: float = (
        0.01  # glare areas grown by this share of the image height before lights there are judged
    )
