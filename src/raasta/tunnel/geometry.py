"""Directions of image pixels, and where a light seen in that direction sits relative to the camera.

A pixel's direction is an azimuth (left/right, radians, positive to the right of the image centre) and an elevation
(up/down, positive up). For a 360° (equirectangular) image both follow from the pixel position alone; for an
ordinary (perspective) image from the focal length.

A tunnel light at height ``H`` above the camera, ``L`` to the side of the camera's track and ``z`` ahead along it is
seen at azimuth ``a`` (from the tunnel axis) and elevation ``e`` with::

    L / H = sin(a) * cot(e)        the same for every light of one row (its "row key")
    z / H = cos(a) * cot(e)        its position along the tunnel, in units of its height

so the lights of a row sit at evenly spaced ``z / H`` whatever their real height, and neither depends on the
camera's exposure.
"""

from __future__ import annotations

import numpy as np


def equirect_directions(
    u: np.ndarray, v: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth and elevation of pixel (u, v) in a full 360° x 180° equirectangular image (centre column = 0)."""
    az = (np.asarray(u, dtype=float) + 0.5) / width * 2 * np.pi - np.pi
    el = np.pi / 2 - (np.asarray(v, dtype=float) + 0.5) / height * np.pi
    return az, el


def perspective_directions(
    u: np.ndarray, v: np.ndarray, width: int, height: int, focal: float
) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth and elevation of pixel (u, v) of a pinhole image; ``focal`` relative to the larger image side
    (Mapillary's ``camera_parameters[0]``). The camera is assumed level."""
    f = focal * max(width, height)
    x = (np.asarray(u, dtype=float) + 0.5 - width / 2) / f
    y = (height / 2 - np.asarray(v, dtype=float) - 0.5) / f
    az = np.arctan(x)
    el = np.arctan2(y, np.sqrt(1 + x * x))
    return az, el


def row_coordinates(
    az: np.ndarray, el: np.ndarray, axis_az: float
) -> tuple[np.ndarray, np.ndarray]:
    """(row key L/H, along-tunnel position z/H) of lights seen at (az, el), the tunnel axis being at ``axis_az``.
    Only meaningful for lights above the camera (el > 0) and ahead of it (|a| < 90°)."""
    a = np.angle(np.exp(1j * (np.asarray(az, dtype=float) - axis_az)))
    cot = 1.0 / np.tan(np.asarray(el, dtype=float))
    return np.sin(a) * cot, np.cos(a) * cot


def project(
    lights_lhz: np.ndarray,
    kind: str,
    width: int,
    height: int,
    focal: float = 0.8,
    axis_az: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pixel positions of lights at (L, H, z) metres from the camera: the inverse of the above, used to draw test
    images. Returns (u, v); lights behind the camera get NaN."""
    lhz = np.asarray(lights_lhz, dtype=float)
    lat, hgt, z = lhz[:, 0], lhz[:, 1], lhz[:, 2]
    a = np.arctan2(lat, z) + axis_az
    el = np.arctan2(hgt, np.hypot(lat, z))
    if kind == "spherical":
        u = (a + np.pi) / (2 * np.pi) * width - 0.5
        v = (np.pi / 2 - el) / np.pi * height - 0.5
        return u, v
    f = focal * max(width, height)
    ok = z > 0.1
    x = np.where(ok, lat / np.where(ok, z, 1), np.nan)
    y = np.where(ok, hgt / np.where(ok, z, 1), np.nan)
    return x * f + width / 2 - 0.5, height / 2 - y * f - 0.5
