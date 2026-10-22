"""Finding tunnel lights in one image, and the gaps in their rows.

Lights are small, compact spots much brighter than their surroundings, above the camera's eye level. Large bright
areas (daylight at a portal, the sky) and anything below the horizon (headlights, reflections on the road) are left
out. Each light's direction gives its row and its position along the tunnel (``geometry``); in each row the lights
should be evenly spaced, so a gap of about twice the usual spacing or more is a light that is out or missing.

Everything is relative within one image, so the camera's automatic exposure does not matter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from raasta.tunnel.config import TunnelConfig
from raasta.tunnel.geometry import equirect_directions, perspective_directions, row_coordinates


@dataclass
class Light:
    u: float  # pixel column of the spot's centre
    v: float  # pixel row
    area: int  # pixels
    peak: float  # brightest luminance in the spot, 0-255
    az: float = 0.0
    el: float = 0.0
    key: float = 0.0  # row key L/H
    z: float = 0.0  # position along the tunnel, in units of the light's height
    row: int = -1


@dataclass
class Row:
    key: float  # L/H of the row: negative left of the axis, positive right
    z: list[float]  # positions of its lights, sorted, in units of height
    spacing: float  # usual spacing between neighbours (median), same units
    gaps: list[tuple[float, float, int]] = field(
        default_factory=list
    )  # (from z, to z, lights missing)

    @property
    def side(self) -> str:
        return "left" if self.key < -0.2 else "right" if self.key > 0.2 else "centre"


@dataclass
class ImageLights:
    lights: list[Light]
    rows: list[Row]
    axis_az: float
    usable: bool
    reason: str = ""

    @property
    def missing(self) -> int:
        return sum(n for r in self.rows for _, _, n in r.gaps)


def luminance(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb, dtype=float)
    if a.ndim == 2:
        return a
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def find_spots(rgb: np.ndarray, cfg: TunnelConfig) -> list[Light]:
    """Bright compact spots: luminance above both an absolute level and the image's own bright tail."""
    y = luminance(rgb)
    h, w = y.shape
    level = max(cfg.spot_min_luminance, float(np.percentile(y, cfg.spot_percentile)))
    mask = y >= level
    labels, n = ndimage.label(mask)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(y), labels, idx)
    peak = ndimage.maximum(y, labels, idx)
    centre = ndimage.center_of_mass(y, labels, idx)
    boxes = ndimage.find_objects(labels)
    out = []
    max_area = cfg.spot_max_area_share * h * w
    for k in range(n):
        if area[k] < cfg.spot_min_area or area[k] > max_area:
            continue
        sl = boxes[k]
        bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if area[k] < cfg.spot_min_fill * bh * bw:  # a streak or a ragged glare, not a lamp
            continue
        cy, cx = centre[k]
        out.append(Light(float(cx), float(cy), int(area[k]), float(peak[k])))
    return out


def find_axis(az: np.ndarray, el: np.ndarray, pixel: float, cfg: TunnelConfig) -> float:
    """The tunnel axis: the direction for which every row's key (L/H) stays the same along the row.

    For a wrong axis a row is not parallel to it, so the key of its lights drifts with distance. Each candidate
    direction is scored by how tightly the well-measured lights ahead fall into rows (spread of keys within each
    group of neighbours) and how many of them join a row; a 2° search over the full circle, then 0.1° around the
    best."""
    sigma = cfg.centroid_px * pixel * (1.0 + 1.0 / np.tan(el) ** 2)
    well = sigma < cfg.row_key_tol / 2

    def score(axis: float) -> float:
        key, z = row_coordinates(az[well], el[well], axis)
        ahead = z > 0
        k = np.sort(key[ahead])
        if len(k) < cfg.min_lights:
            return np.inf
        labels = _cluster_1d(k, cfg.row_key_tol)
        spread, loose = 0.0, 0
        for lab in np.unique(labels):
            member = k[labels == lab]
            if len(member) < 2:
                loose += 1
            else:
                spread += float(member.max() - member.min())
        return (
            spread + cfg.row_key_tol * loose - 0.01 * len(k)
        )  # more lights in rows ahead is better

    coarse = np.radians(np.arange(-180, 180, 2.0))
    best = float(coarse[int(np.argmin([score(a) for a in coarse]))])
    fine = best + np.radians(np.arange(-2.0, 2.0001, 0.1))
    return float(np.angle(np.exp(1j * fine[int(np.argmin([score(a) for a in fine]))])))


def _glare_mask(rgb: np.ndarray, cfg: TunnelConfig) -> np.ndarray:
    """Large bright areas (daylight at a portal, sky), grown by a margin: lights there cannot be seen."""
    y = luminance(rgb)
    h, w = y.shape
    labels, n = ndimage.label(y >= cfg.spot_min_luminance)
    if n == 0:
        return np.zeros_like(y, dtype=bool)
    area = ndimage.sum(np.ones_like(y), labels, np.arange(1, n + 1))
    big = np.isin(labels, np.flatnonzero(area > cfg.spot_max_area_share * h * w) + 1)
    grown: np.ndarray = ndimage.binary_dilation(big, iterations=max(2, int(cfg.glare_margin * h)))
    return grown


def _hidden(
    z: np.ndarray,
    key: float,
    axis_az: float,
    camera: str,
    w: int,
    h: int,
    focal: float | None,
    glare: np.ndarray,
) -> bool:
    """Whether a light of this row at positions z (units of its height) would fall in the glare."""
    from raasta.tunnel.geometry import project

    lhz = np.column_stack([np.full(len(z), key), np.ones(len(z)), z])
    u, v = project(
        lhz, "spherical" if camera == "spherical" else "perspective", w, h, focal or 1.0, axis_az
    )
    for uu, vv in zip(u, v, strict=True):
        if not (np.isfinite(uu) and np.isfinite(vv)):
            return True
        x, y = round(uu), round(vv)
        if not (0 <= x < w and 0 <= y < h) or glare[y, x]:
            return True
    return False


def _cluster_1d(values: np.ndarray, tol: float) -> np.ndarray:
    """Labels of 1-D clusters: sorted values closer than ``tol`` to their neighbour share a label."""
    order = np.argsort(values)
    labels = np.empty(len(values), dtype=int)
    current = 0
    for i, j in enumerate(order):
        if i and values[j] - values[order[i - 1]] > tol:
            current += 1
        labels[j] = current
    return labels


def analyse(
    rgb: np.ndarray,
    camera: str,
    cfg: TunnelConfig,
    focal: float | None = None,
    axis_az: float | None = None,
    spots: list[Light] | None = None,
) -> ImageLights:
    """Lights, rows and gaps in one tunnel image. ``camera`` is ``spherical`` or ``perspective`` (then ``focal``,
    relative to the larger side, is needed). ``axis_az`` is the tunnel axis's azimuth in the image; when not given
    it is taken from the most distant lights (lowest above the horizon), where the rows meet.

    Each light's position along the tunnel is uncertain by about ``centroid_px`` x (angle of one pixel) x
    (1 + cot² elevation) in units of its height: small for near lights, large for far ones. Rows are formed from
    the well-measured lights, the rest joined to the nearest row; a gap is judged only between two lights both
    known to ``gap_precision`` of the row's spacing.

    ``spots`` are the lit lights when already found (``raasta.tunnel.lamps`` from the trained detector); by default
    they are the image's bright compact spots."""
    h, w = np.asarray(rgb).shape[:2]
    if spots is None:
        spots = find_spots(rgb, cfg)
    us, vs = np.array([s.u for s in spots]), np.array([s.v for s in spots])
    if camera == "spherical":
        az, el = equirect_directions(us, vs, w, h)
        pixel = np.pi / h
    else:
        if not focal:
            return ImageLights(spots, [], 0.0, False, "no focal length for a perspective image")
        az, el = perspective_directions(us, vs, w, h, focal)
        pixel = 1.0 / (focal * max(w, h))
    keep = [i for i in range(len(spots)) if el[i] > np.radians(cfg.min_elevation_deg)]
    lights = [spots[i] for i in keep]
    for s, a, e in zip(lights, az[keep], el[keep], strict=True):
        s.az, s.el = float(a), float(e)
    if len(lights) < cfg.min_lights:
        return ImageLights(lights, [], 0.0, False, f"only {len(lights)} lights seen")
    if axis_az is None:
        axis_az = find_axis(
            np.array([s.az for s in lights]), np.array([s.el for s in lights]), pixel, cfg
        )
    key, z = row_coordinates(
        np.array([s.az for s in lights]), np.array([s.el for s in lights]), axis_az
    )
    for s, k, zz in zip(lights, key, z, strict=True):
        s.key, s.z = float(k), float(zz)
    lights = [s for s in lights if s.z > 0]
    if len(lights) < cfg.min_lights:
        return ImageLights(lights, [], axis_az, False, "too few lights ahead")
    sigma = {id(s): cfg.centroid_px * pixel * (1.0 + 1.0 / np.tan(s.el) ** 2) for s in lights}
    well = [s for s in lights if sigma[id(s)] < cfg.row_key_tol / 2]
    if len(well) < cfg.min_row_lights:
        return ImageLights(lights, [], axis_az, False, "lights too far or too small to measure")
    labels = _cluster_1d(np.array([s.key for s in well]), cfg.row_key_tol)
    groups = [
        [s for s, lb in zip(well, labels, strict=True) if lb == lab] for lab in np.unique(labels)
    ]
    groups = [
        g for g in groups if len(g) >= 2
    ]  # a row's own dead lights must not hide it: judged on the total below
    if not groups:
        return ImageLights(lights, [], axis_az, False, "no row of lights")
    centres = [float(np.median([s.key for s in g])) for g in groups]
    for (
        s
    ) in lights:  # the less precise lights join the nearest row when they plausibly belong to it
        if any(s is t for g in groups for t in g):
            continue
        k = int(np.argmin([abs(s.key - c) for c in centres]))
        if abs(s.key - centres[k]) < max(cfg.row_key_tol, 3 * sigma[id(s)]):
            groups[k].append(s)
    glare = _glare_mask(rgb, cfg)
    rows: list[Row] = []
    for g, c in zip(groups, centres, strict=True):
        if len(g) < cfg.min_row_lights:
            continue
        g.sort(key=lambda s: s.z)
        for s in g:
            s.row = len(rows)
        zs = [s.z for s in g]
        sig = [sigma[id(s)] for s in g]
        near = [
            b - a
            for a, b, sa, sb in zip(zs, zs[1:], sig, sig[1:], strict=False)
            if max(sa, sb) < 0.5
        ]
        if len(near) < 2:
            continue
        spacing = float(np.median(near))
        gaps = []
        for a, b, sa, sb in zip(zs, zs[1:], sig, sig[1:], strict=False):
            if max(sa, sb) > cfg.gap_precision * spacing:
                break  # further lights are too imprecise to tell a gap from crowding
            n = round((b - a) / spacing) - 1
            if b - a >= cfg.gap_factor * spacing and n >= 1:
                expected = np.linspace(a, b, n + 2)[1:-1]
                if _hidden(expected, c, axis_az, camera, w, h, focal, glare):
                    break  # where the missing light should be there is glare (a portal): beyond here not judged
                gaps.append((float(a), float(b), n))
        rows.append(Row(c, zs, spacing, gaps))
    if not rows:
        return ImageLights(lights, [], axis_az, False, "no row of evenly spaced lights")
    return ImageLights(lights, rows, axis_az, True)
