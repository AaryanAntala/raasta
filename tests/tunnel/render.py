"""Synthetic tunnel images with known lights, for the tunnel checks' tests.

Rows of lamps along the walls (and optionally the ceiling) at a fixed spacing, seen from a camera driving along the
tunnel; some lamps can be left out (dead). Optional daylight at the far portal and headlights below the horizon.
"""

from __future__ import annotations

import numpy as np

from raasta.tunnel.geometry import project


def lamps(
    rows: list[tuple[float, float]],
    spacing: float,
    first: float,
    last: float,
    dead: set[tuple[int, float]] = frozenset(),
) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """(L, H, z) of every lit lamp, and the (row, z) of the dead ones. ``rows`` are (L, H) in metres from the camera."""
    lit, off = [], []
    for r, (lat, hgt) in enumerate(rows):
        for z in np.arange(first, last + 1e-9, spacing):
            if (r, round(float(z), 3)) in {(a, round(b, 3)) for a, b in dead}:
                off.append((r, float(z)))
            else:
                lit.append((lat, hgt, float(z)))
    return np.array(lit), off


def render(
    lit: np.ndarray,
    kind: str = "spherical",
    width: int = 4096,
    height: int = 2048,
    focal: float = 0.8,
    axis_az: float = 0.0,
    lamp_m: float = 0.5,
    portal: bool = False,
    headlights: bool = False,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((height, width), 45.0) + rng.normal(0, 4, (height, width))
    yy, xx = np.mgrid[0:height, 0:width]
    u, v = project(lit, kind, width, height, focal, axis_az)
    dist = np.linalg.norm(lit, axis=1)
    px_per_rad = height / np.pi if kind == "spherical" else focal * max(width, height)
    for uu, vv, d in zip(u, v, dist, strict=True):
        if not (np.isfinite(uu) and np.isfinite(vv)) or not (0 <= uu < width and 0 <= vv < height):
            continue
        r = max(1.3, lamp_m / d * px_per_rad / 2)
        x0, x1 = int(max(0, uu - 3 * r)), int(min(width, uu + 3 * r + 2))
        y0, y1 = int(max(0, vv - 3 * r)), int(min(height, vv + 3 * r + 2))
        blob = 255 * np.exp(
            -((xx[y0:y1, x0:x1] - uu) ** 2 + (yy[y0:y1, x0:x1] - vv) ** 2) / (2 * (0.6 * r) ** 2)
        )
        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], blob)
    if portal:  # daylight at the far end: a large, saturated patch on the axis at the horizon
        pu, pv = project(np.array([[0.0, 0.5, 400.0]]), kind, width, height, focal, axis_az)
        rad = height * 0.04
        img[((xx - pu[0]) ** 2 + (yy - pv[0]) ** 2) < rad**2] = 255
    if headlights:  # an oncoming car below the horizon
        hu, hv = project(
            np.array([[-1.5, -0.8, 30.0], [-3.0, -0.8, 30.0]]), kind, width, height, focal, axis_az
        )
        for a, b in zip(hu, hv, strict=True):
            img[((xx - a) ** 2 + (yy - b) ** 2) < 16] = 255
    rgb = np.repeat(np.clip(img, 0, 255)[..., None], 3, axis=2)
    return rgb.astype(np.uint8)
