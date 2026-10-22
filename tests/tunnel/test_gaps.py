"""Lamps out found without the camera's pose: tilted and rolled cameras, both image kinds, noise, curves."""

from __future__ import annotations

import numpy as np
import pytest

from raasta.tunnel.config import TunnelConfig
from raasta.tunnel.gaps import Seen, image_gaps, pixel_of

CFG = TunnelConfig()
W, H, FOCAL = 2048, 1152, 0.85


def rotation(pitch_deg: float, roll_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    p, r, y = np.radians([pitch_deg, roll_deg, yaw_deg])
    rx = np.array(
        [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
    )  # tilt about the side axis
    ry = np.array(
        [[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]]
    )  # roll about forward
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])  # turn
    return rz @ ry @ rx


def view(
    points: np.ndarray,
    kind: str = "perspective",
    rot: np.ndarray | None = None,
    noise_px: float = 0.0,
    seed: int = 0,
) -> list[Seen]:
    """Pixels of 3-D points (x right, y forward, z up, metres) seen by a camera turned by ``rot``."""
    rng = np.random.default_rng(seed)
    rot = np.eye(3) if rot is None else rot
    w, h = (W, W // 2) if kind == "spherical" else (W, H)
    out = []
    for p in points:
        ray = rot.T @ (p / np.linalg.norm(p))
        u, v = pixel_of(ray, kind, w, h, FOCAL)
        if np.isfinite(u) and 0 <= u < w and 0 <= v < h:
            out.append(
                Seen(u + rng.normal(0, noise_px), v + rng.normal(0, noise_px), max(1.0, noise_px))
            )
    return out


def row(
    lateral: float = 0.0,
    height: float = 4.0,
    spacing: float = 12.0,
    n: int = 12,
    start: float = 8.0,
    skip=(),
):
    return np.array([[lateral, start + k * spacing, height] for k in range(n) if k not in skip])


def run(seen: list[Seen], kind: str = "perspective"):
    w, h = (W, W // 2) if kind == "spherical" else (W, H)
    return image_gaps(seen, kind, w, h, FOCAL if kind == "perspective" else None, CFG)


@pytest.mark.parametrize("pitch,roll", [(0, 0), (6, 0), (-4, 3), (8, -5)])
def test_no_false_gap_whatever_the_tilt(pitch: float, roll: float) -> None:
    res = run(view(row(), rot=rotation(pitch, roll)))
    assert res.usable and res.missing == 0


@pytest.mark.parametrize("pitch,roll", [(0, 0), (6, 0), (-4, 3), (8, -5)])
def test_one_lamp_out_found_whatever_the_tilt(pitch: float, roll: float) -> None:
    seen = view(row(skip={3}), rot=rotation(pitch, roll))
    res = run(seen)
    assert res.missing == 1
    (r,) = res.rows
    ((_before, _after, n),) = r.gaps
    assert n == 1
    # the missing lamp's expected pixel is where the real lamp would have been
    true = view(row()[[3]], rot=rotation(pitch, roll))[0]
    pu, pv = r.missing_at[0]
    assert np.hypot(pu - true.u, pv - true.v) < 3


def test_two_lamps_out_in_a_run() -> None:
    res = run(view(row(skip={2, 3})))
    assert res.missing == 2


def test_spherical_image_with_lamps_behind_and_ahead() -> None:
    lamps = np.array([[2.0, y, 4.0] for y in np.arange(-60.0, 120.0, 12.0)])
    ok = run(view(lamps, "spherical", rotation(3, 2, 30)), "spherical")
    assert ok.usable and ok.missing == 0
    out = run(view(np.delete(lamps, 7, axis=0), "spherical", rotation(3, 2, 30)), "spherical")
    assert out.missing == 1


def test_two_rows_are_judged_separately() -> None:
    both = np.vstack([row(-4.0), row(4.0, skip={4})])
    res = run(view(both, rot=rotation(5, 2)))
    assert len(res.rows) == 2
    assert sorted(len(r.gaps) for r in res.rows) == [0, 1]


def test_pixel_noise_does_not_make_gaps() -> None:
    misses = sum(
        run(view(row(), rot=rotation(5, 2), noise_px=1.0, seed=s)).missing for s in range(20)
    )
    assert misses <= 1


def test_far_lamps_are_not_judged() -> None:
    # the 10th lamp out, 116 m ahead: its neighbours are too close together in the image to tell
    res = run(view(row(n=14, skip={10})))
    assert res.missing == 0


def test_curved_row_is_not_judged_as_gaps() -> None:
    radius = 150.0
    ang = np.arange(12) * 12.0 / radius
    curve = np.column_stack(
        [radius * (1 - np.cos(ang)), 8 + radius * np.sin(ang), np.full(12, 4.0)]
    )
    assert run(view(curve)).missing == 0


def test_too_few_lamps() -> None:
    res = run(view(row(n=3)))
    assert not res.usable


def test_perspective_needs_focal() -> None:
    res = image_gaps(view(row()), "perspective", W, H, None, CFG)
    assert not res.usable and "focal" in res.reason


def test_known_vanishing_direction_finds_a_lamp_out_next_to_the_nearest() -> None:
    # 5 lamps seen, the second one out: with the vanishing angle free the fit can absorb it; known from the drive
    # (the camera is fixed to the car), it cannot
    rot = rotation(5, 2)
    lamps = row(n=7, start=14.0, skip={1})  # first visible lamp, then one out
    seen = view(lamps, rot=rot)
    vanish = rot.T @ np.array([0.0, 1.0, 0.0])
    res = image_gaps(seen, "perspective", W, H, FOCAL, CFG, vanish=vanish)
    assert res.missing == 1
    ok = image_gaps(
        view(row(n=7, start=14.0), rot=rot), "perspective", W, H, FOCAL, CFG, vanish=vanish
    )
    assert ok.missing == 0


def test_vanishing_direction_off_the_row_plane_is_ignored() -> None:
    rot = rotation(5, 2)
    off = rot.T @ np.array([0.3, 1.0, 0.0])  # 17 degrees off: not this row's direction
    res = image_gaps(
        view(row(skip={3}), rot=rot),
        "perspective",
        W,
        H,
        FOCAL,
        CFG,
        vanish=off / np.linalg.norm(off),
    )
    assert res.missing == 1  # fitted freely, as without it
