"""Finding tunnel lights and the dead ones, on synthetic images where the answer is known."""

from __future__ import annotations

import numpy as np
import pytest

from raasta.tunnel import TunnelConfig, analyse
from raasta.tunnel.geometry import (
    equirect_directions,
    perspective_directions,
    project,
    row_coordinates,
)
from tests.tunnel.render import lamps, render

CFG = TunnelConfig()
WALLS = [
    (-4.5, 3.5),
    (4.5, 3.5),
]  # lamps on both walls, 4.5 m to the side and 3.5 m above the camera


def found_gaps_m(res, rows_lh) -> list[tuple[int, float, float]]:
    """(row index by side, from, to) of the gaps found, in metres (z/H x H)."""
    out = []
    for row in res.rows:
        r = 0 if row.key < 0 else 1
        h = rows_lh[r][1]
        out += [(r, a * h, b * h) for a, b, _ in row.gaps]
    return out


# --------------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["spherical", "perspective"])
def test_projection_round_trip(kind: str) -> None:
    pts = np.array([[-4.5, 3.5, 10.0], [4.5, 3.5, 30.0], [0.0, 5.0, 60.0]])
    u, v = project(pts, kind, 4096, 2048, focal=0.8)
    if kind == "spherical":
        az, el = equirect_directions(u, v, 4096, 2048)
    else:
        az, el = perspective_directions(u, v, 4096, 2048, 0.8)
    key, z = row_coordinates(az, el, 0.0)
    np.testing.assert_allclose(key, pts[:, 0] / pts[:, 1], atol=1e-9)
    np.testing.assert_allclose(z, pts[:, 2] / pts[:, 1], atol=1e-9)


# --------------------------------------------------------------------------------------------
# dead lights
# --------------------------------------------------------------------------------------------
def test_all_lights_working_gives_no_gap() -> None:
    lit, _ = lamps(WALLS, 8.0, 3.0, 200.0)
    res = analyse(render(lit), "spherical", CFG)
    assert res.usable and len(res.rows) == 2
    assert res.missing == 0
    for row in res.rows:
        assert row.spacing * 3.5 == pytest.approx(8.0, rel=0.05)
    assert {r.side for r in res.rows} == {"left", "right"}


def test_dead_lights_found_where_they_are() -> None:
    dead = {(0, 27.0), (1, 43.0)}
    lit, off = lamps(WALLS, 8.0, 3.0, 200.0, dead)
    res = analyse(render(lit), "spherical", CFG)
    gaps = found_gaps_m(res, WALLS)
    assert res.missing == 2
    for r, z in off:
        assert any(gr == r and a < z < b for gr, a, b in gaps), (r, z, gaps)


def test_two_dead_in_a_row_count_as_two() -> None:
    lit, _ = lamps(WALLS, 8.0, 3.0, 200.0, {(0, 27.0), (0, 35.0)})
    res = analyse(render(lit), "spherical", CFG)
    (gap,) = [g for row in res.rows for g in row.gaps]
    assert gap[2] == 2


def test_portal_daylight_and_headlights_are_not_lamps() -> None:
    lit, _ = lamps(WALLS, 8.0, 3.0, 200.0)
    res = analyse(render(lit, portal=True, headlights=True), "spherical", CFG)
    assert res.usable and res.missing == 0
    assert all(s.el > 0 for s in res.lights)
    assert max(s.area for s in res.lights) < CFG.spot_max_area_share * 4096 * 2048


def test_camera_not_facing_along_the_tunnel() -> None:
    lit, _off = lamps(WALLS, 8.0, 3.0, 200.0, {(1, 35.0)})
    res = analyse(render(lit, axis_az=np.radians(40)), "spherical", CFG)
    assert res.axis_az == pytest.approx(np.radians(40), abs=np.radians(3))
    gaps = found_gaps_m(res, WALLS)
    assert len(gaps) == 1 and gaps[0][0] == 1 and gaps[0][1] < 35.0 < gaps[0][2]


def test_perspective_camera() -> None:
    lit, _off = lamps(WALLS, 8.0, 3.0, 200.0, {(0, 43.0)})
    img = render(lit, "perspective", 1920, 1080, focal=0.8)
    res = analyse(img, "perspective", CFG, focal=0.8)
    assert res.usable and res.missing == 1
    r, a, b = found_gaps_m(res, WALLS)[0]
    assert r == 0 and a < 43.0 < b
    assert analyse(img, "perspective", CFG).reason.startswith("no focal length")


def test_low_resolution_does_not_invent_far_gaps() -> None:
    """At thumbnail size a pixel far away is metres of tunnel: far steps are not judged, so no false gaps."""
    lit, _ = lamps(WALLS, 8.0, 3.0, 200.0)
    res = analyse(render(lit, width=1024, height=512), "spherical", CFG)
    assert res.missing == 0


def test_too_few_lights() -> None:
    lit, _ = lamps(WALLS[:1], 8.0, 3.0, 20.0)
    res = analyse(render(lit), "spherical", CFG)
    assert not res.usable and res.reason
