"""Lamps out in a row, found without knowing how the camera is mounted.

A straight row of lamps and the camera lie in one plane, so the directions to the lamps lie on one great circle. In
that plane, a lamp at distance ``s`` along the row, seen at angle ``alpha`` from the row's vanishing direction, has

    cot alpha = s / p        (p: the row's distance from the camera)

so for evenly spaced lamps ``cot alpha`` is evenly spaced, whatever the camera's tilt and roll, its height, or the real
spacing. The vanishing direction is the only unknown and is found by fitting. A step of about twice the usual one is
a lamp out. Only the mapping from pixel to direction is needed: a 360° image, or the focal length of an ordinary one.

The row-and-height geometry of ``lights.analyse`` needs the camera level. Real dashcams and phones are tilted a few
degrees, which moved every light, so on real tunnel images most of its gaps were in the wrong place.

How precisely ``cot alpha`` is known falls quickly with distance (``sigma / sin(alpha)^2``), so gaps are judged only where both
neighbouring lamps are known to ``gap_step_precision`` of the spacing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from raasta.tunnel.config import TunnelConfig
from raasta.tunnel.geometry import equirect_directions, perspective_directions


@dataclass(frozen=True)
class Seen:
    """A lit lamp in an image: centre and how precisely it is known, in pixels."""

    u: float
    v: float
    sigma_px: float = 1.0


@dataclass
class RowGaps:
    lamps: list[int]  # indices into the image's lamps, near to far
    spacing: float  # usual step of cot alpha
    judged: int  # steps judged (both ends precise enough)
    gaps: list[tuple[int, int, int]] = field(
        default_factory=list
    )  # (lamp before, lamp after, lamps missing)
    missing_at: list[tuple[float, float]] = field(
        default_factory=list
    )  # pixel where each missing lamp should be
    fit: float = 0.0  # chi-squared per judged step
    #: position of each lamp along the row as cot alpha (near to far, same order as ``lamps``): distance ahead
    #: divided by the row's distance from the camera. One scale turns it into metres (``drive``).
    x: list[float] = field(default_factory=list)
    x_missing: list[float] = field(default_factory=list)  # the same for each missing lamp
    #: x of the far end of the farthest judged step: gaps nearer than this are seen
    judged_to: float = float("nan")
    vanish: tuple[float, float, float] | None = (
        None  # the row's vanishing direction, in the camera's frame
    )


@dataclass
class ImageGaps:
    rows: list[RowGaps]
    usable: bool
    reason: str = ""

    @property
    def missing(self) -> int:
        return sum(n for r in self.rows for _, _, n in r.gaps)

    @property
    def judged(self) -> int:
        return sum(r.judged for r in self.rows)


def rays(
    u: np.ndarray, v: np.ndarray, kind: str, width: int, height: int, focal: float | None
) -> tuple[np.ndarray, float]:
    """Unit direction vectors of pixels (x right, y forward, z up in the camera's frame), and one pixel's angle."""
    if kind == "spherical":
        az, el = equirect_directions(u, v, width, height)
        pixel = 2 * np.pi / width
    else:
        if not focal:
            raise ValueError("a perspective image needs its focal length")
        az, el = perspective_directions(u, v, width, height, focal)
        pixel = 1.0 / (focal * max(width, height))
    r = np.column_stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    return r, float(pixel)


def pixel_of(
    ray: np.ndarray, kind: str, width: int, height: int, focal: float | None
) -> tuple[float, float]:
    """Inverse of ``rays`` for one direction."""
    x, y, z = (float(c) for c in ray)
    if kind == "spherical":
        az, el = np.arctan2(x, y), np.arcsin(np.clip(z, -1, 1))
        return (az + np.pi) / (2 * np.pi) * width - 0.5, (np.pi / 2 - el) / np.pi * height - 0.5
    f = (focal or 1.0) * max(width, height)
    if y <= 0:
        return float("nan"), float("nan")
    return x / y * f + width / 2 - 0.5, height / 2 - z / y * f - 0.5


def find_rows(
    r: np.ndarray, sigma: np.ndarray, cfg: TunnelConfig
) -> list[tuple[list[int], np.ndarray]]:
    """Groups of lamps whose directions lie on one great circle (a straight row), largest first, with its normal.
    Lamps with an infinite ``sigma`` are left out."""
    left = [k for k in range(len(r)) if np.isfinite(sigma[k])]
    rows = []
    while len(left) >= cfg.min_row_lights:
        best: tuple[int, float, list[int], np.ndarray] | None = None
        for a in range(len(left)):
            for b in range(a + 1, len(left)):
                ia, ib = left[a], left[b]
                n = np.cross(r[ia], r[ib])
                norm = float(np.linalg.norm(n))
                if norm < np.sin(np.radians(1.0)):  # too close together to define a plane
                    continue
                n = n / norm
                off = np.abs(r[left] @ n)
                tol = 3 * sigma[left] + np.radians(cfg.row_plane_tol_deg)
                members = [left[k] for k in np.flatnonzero(off < tol)]
                resid = float(np.sum((off[off < tol] / tol[off < tol]) ** 2))
                if best is None or (len(members), -resid) > (best[0], -best[1]):
                    best = (len(members), resid, members, n)
        if best is None or best[0] < cfg.min_row_lights:
            break
        rows.append((best[2], best[3]))
        left = [k for k in left if k not in best[2]]
    return rows


def _fit(
    theta: np.ndarray, sig: np.ndarray, cfg: TunnelConfig, delta_fixed: float | None = None
) -> tuple[float, float, np.ndarray, float, np.ndarray] | None:
    """Vanishing angle, spacing, steps (in spacings) and cost for lamps at in-plane angles ``theta`` (ascending,
    far end last). With ``delta_fixed`` the vanishing angle is ``theta[-1] + delta_fixed`` (known from the drive)
    and only the spacing is fitted. Returns None when no fit is possible."""
    best = None
    deltas = np.geomspace(1e-3, 1.2, 240) if delta_fixed is None else np.array([delta_fixed])
    needed = 3 if delta_fixed is None else 2  # each fitted unknown uses up one step
    for delta in deltas:
        alpha = theta[-1] + delta - theta  # > 0, smallest for the farthest lamp
        if alpha.max() >= np.pi:
            continue
        x = 1.0 / np.tan(alpha)
        sx = sig / np.sin(alpha) ** 2
        d_ = np.diff(x)
        sd = np.hypot(sx[:-1], sx[1:])
        if np.any(d_ <= 0):
            continue
        for d0 in np.concatenate([d_, d_ / 2]):
            if d0 <= 0:
                continue
            for _ in range(2):  # assign whole steps, then refine the spacing from them
                m = np.maximum(1, np.round(d_ / d0))
                w = 1 / sd**2
                d0 = float(np.sum(w * d_ * m) / np.sum(w * m * m))
            m = np.maximum(1, np.round(d_ / d0))
            precise = sd < cfg.gap_step_precision * d0
            if precise.sum() < needed:  # one step must be left over as a check
                continue
            # every step counts towards the fit (far lamps pin the vanishing direction); missing lamps are only
            # called, and only cost, where the step is precise enough to tell
            chi = ((d_ - m * d0) / sd) ** 2
            cost = float(np.sum(chi) + cfg.gap_cost * np.sum((m > 1)[precise]))
            if best is None or cost < best[3]:
                best = (float(theta[-1] + delta), d0, m, cost, precise)
    return best


def _one_fitting(theta: np.ndarray, sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lamps to keep (and their angular precision) when two detections are parts of one fitting (a two-tube
    luminaire): much closer together than the row's spacing on both sides. ``theta`` ascending."""
    keep = np.ones(len(theta), dtype=bool)
    sig = sig.copy()
    step = np.diff(theta)
    for i in range(len(step)):
        around = [step[j] for j in (i - 1, i + 1) if 0 <= j < len(step) and keep[j + 1]]
        if around and keep[i] and step[i] < 0.3 * min(around):
            keep[i + 1] = False
            sig[i] = max(sig[i], step[i] / 2)
    return keep, sig


def _lit_at(luma: np.ndarray, u: float, v: float, radius: float, cfg: TunnelConfig) -> bool:
    """Whether there is a lit lamp's bright core within ``radius`` pixels of (u, v)."""
    h, w = luma.shape
    if not (np.isfinite(u) and np.isfinite(v)):
        return False
    x0, x1 = max(0, int(u - radius)), min(w, int(u + radius) + 1)
    y0, y1 = max(0, int(v - radius)), min(h, int(v + radius) + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = (xx - u) ** 2 + (yy - v) ** 2 <= radius**2
    return int((luma[y0:y1, x0:x1][disc] >= cfg.spot_min_luminance).sum()) >= cfg.lamp_core_min_px


def image_gaps(
    seen: list[Seen], kind: str, width: int, height: int, focal: float | None, cfg: TunnelConfig,
    glare: np.ndarray | None = None, luma: np.ndarray | None = None, vanish: np.ndarray | None = None,
) -> ImageGaps:  # fmt: skip
    """Rows of lit lamps in one image and the lamps missing from them.

    With the image's luminance ``luma``, each place where a lamp should be is looked at before it is called out: a
    bright core there is a lit lamp the detector missed, not a lamp out.

    ``vanish`` is the tunnel's vanishing direction in the camera's frame, when known from neighbouring photos of the
    same drive (the camera is fixed to the car). A row whose plane holds it is then fitted with the vanishing angle
    fixed, which leaves one more step as a check: a lamp out next to the nearest lamp can no longer be absorbed by
    moving the vanishing angle."""
    if kind not in ("spherical", "perspective"):
        return ImageGaps([], False, f"camera type {kind} not handled")
    if kind == "perspective" and not focal:
        return ImageGaps([], False, "no focal length")
    limit = (cfg.row_max_v_spherical if kind == "spherical" else cfg.row_max_v_perspective) * height
    high = [k for k, s in enumerate(seen) if s.v <= limit]
    if len(high) < cfg.min_row_lights:
        return ImageGaps([], False, f"only {len(high)} lit lamps above eye level")
    r = np.zeros((len(seen), 3))
    sigma = np.full(len(seen), np.inf)  # lamps below eye level: left out of rows
    rh, pixel = rays(
        np.array([seen[k].u for k in high]),
        np.array([seen[k].v for k in high]),
        kind,
        width,
        height,
        focal,
    )
    r[high] = rh
    sigma[high] = np.array([seen[k].sigma_px for k in high]) * pixel
    out = []
    for members, n in find_rows(r, sigma, cfg):
        e1 = r[members[0]]
        e2 = np.cross(n, e1)
        theta = np.arctan2(r[members] @ e2, r[members] @ e1)
        asc = np.argsort(theta)
        keep, sig_m = _one_fitting(theta[asc], sigma[members][asc])
        members = [members[k] for k in asc[keep]]
        theta, row_sigma = theta[asc][keep], sig_m[keep]
        if len(members) < cfg.min_row_lights:
            continue
        fixed_angle = None
        if vanish is not None and abs(float(vanish @ n)) < np.sin(
            np.radians(cfg.vanish_plane_tol_deg)
        ):
            fixed_angle = float(np.arctan2(vanish @ e2, vanish @ e1))
        best = None
        for sign in (1.0, -1.0):  # which end is far is not known: try both
            order = np.argsort(sign * theta)
            th_s = sign * theta[order]
            delta = None
            if fixed_angle is not None:
                delta = float(np.angle(np.exp(1j * (sign * fixed_angle - th_s[-1]))))
                if not 0 < delta < 1.2:
                    continue  # the vanishing direction is not beyond this end
            fit = _fit(th_s, row_sigma[order], cfg, delta)
            if fit is not None and (best is None or fit[3] < best[1][3]):
                best = (sign, fit, order)
        if best is None:
            continue
        sign, (theta_v, d0, m, cost, precise), order = best
        idx = [members[k] for k in order]
        judged = int(precise.sum())
        row = RowGaps(
            idx, d0, judged, fit=(cost - cfg.gap_cost * float(np.sum((m > 1)[precise]))) / len(m)
        )
        if row.fit > cfg.row_max_fit:
            continue  # not evenly spaced along a straight line (a curve, or lamps from two rows)
        th = sign * theta[order]
        x = 1.0 / np.tan(theta_v - th)
        row.x = [float(v) for v in x]
        vd = np.cos(sign * theta_v) * e1 + np.sin(sign * theta_v) * e2
        row.vanish = (float(vd[0]), float(vd[1]), float(vd[2]))
        if precise.any():
            row.judged_to = float(x[int(np.flatnonzero(precise).max()) + 1])
        for k in np.flatnonzero(precise & (m >= 2)):
            missing_px = []
            missing_x = [float(x[k] + j * d0) for j in range(1, int(m[k]))]
            for j in range(1, int(m[k])):
                a = float(np.arctan2(1.0, x[k] + j * d0))  # cot alpha = x  ->  alpha in (0, pi)
                t = sign * (theta_v - a)
                ray = np.cos(t) * e1 + np.sin(t) * e2
                missing_px.append(pixel_of(ray, kind, width, height, focal))
            if glare is not None and any(
                not (0 <= pu < width and 0 <= pv < height) or glare[int(pv), int(pu)]
                for pu, pv in missing_px
                if np.isfinite(pu) and np.isfinite(pv)
            ):
                continue  # where the missing lamp should be there is glare: it may just be unseen
            if (
                luma is not None
            ):  # look: a bright core where the lamp should be is a lit lamp the detector missed
                a_, b_ = seen[idx[k]], seen[idx[k + 1]]
                radius = max(6.0, 0.3 * float(np.hypot(a_.u - b_.u, a_.v - b_.v)) / float(m[k]))
                dark = [not _lit_at(luma, pu, pv, radius, cfg) for pu, pv in missing_px]
                missing_px = [q for q, d in zip(missing_px, dark, strict=True) if d]
                missing_x = [q for q, d in zip(missing_x, dark, strict=True) if d]
                if not missing_px:
                    continue
            row.gaps.append((idx[k], idx[k + 1], len(missing_px)))
            row.missing_at.extend(missing_px)
            row.x_missing.extend(missing_x)
        out.append(row)
    if not out:
        return ImageGaps([], False, "no straight, evenly spaced row of 4 or more lit lamps")
    return ImageGaps(out, True)
