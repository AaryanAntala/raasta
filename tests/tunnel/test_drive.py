"""Combining photos along a drive: the scale, and how many photos must agree before a lamp is reported out."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from raasta.tunnel.config import TunnelConfig
from raasta.tunnel.drive import Photo, combine, positions, scale
from raasta.tunnel.gaps import RowGaps

CFG = TunnelConfig()
# lamp spacing (m), row's distance from the camera (m), metres between photos
SPACING, P, STEP = 7.0, 5.0, 3.5


def photo(
    k: int, out: set[int] = frozenset(), seen_ahead: float = 32.0, miss_also: set[int] = frozenset()
) -> Photo:
    """Photo k of a drive past lamps every SPACING m; lamps in ``out`` are dark. A photo measures the lamps up to
    ``seen_ahead`` m ahead; it calls a dark lamp missing when it has lit lamps on both sides of it."""
    cam = k * STEP
    ahead = [i for i in range(200) if 3.0 < i * SPACING - cam <= seen_ahead + SPACING * 2]
    lit = [i for i in ahead if i not in out and i not in miss_also]
    x = [(i * SPACING - cam) / P for i in lit]
    judged = [v for v in x if v * P <= seen_ahead]
    row = RowGaps(lamps=list(range(len(lit))), spacing=SPACING / P, judged=max(0, len(judged) - 1), x=x,
                  judged_to=max(judged) if judged else float("nan"))  # fmt: skip
    for a, b in pairwise(lit):
        for i in range(a + 1, b):
            if (i * SPACING - cam) <= seen_ahead and (b * SPACING - cam) <= seen_ahead:
                row.x_missing.append((i * SPACING - cam) / P)
                row.missing_at.append((0.0, 0.0))
                row.gaps.append((a, b, 1))
    return Photo(f"p{k}", cam, [], row)


def test_scale_recovers_the_spacing() -> None:
    spacing, est = scale([photo(k) for k in range(30)], CFG)
    assert abs(spacing - SPACING) < 0.3
    assert len(est) == 29


def test_lamp_out_reported_where_it_is() -> None:
    rep = combine([photo(k, out={20}) for k in range(60)], CFG)
    (lo,) = rep.lamps_out
    assert abs(lo.at_m - 20 * SPACING) < SPACING / 2
    assert lo.calls >= 3 and lo.calls >= 0.5 * lo.measured_by


def test_no_lamp_out_on_a_lit_drive() -> None:
    rep = combine([photo(k) for k in range(60)], CFG)
    assert rep.lamps_out == [] and rep.suspects == []
    assert abs(rep.spacing_m - SPACING) < 0.3


def test_a_lamp_missed_in_one_photo_is_only_a_suspect() -> None:
    # the detector misses lit lamp 20 in photo 35 only: one call, not reported
    photos = [photo(k, miss_also={20} if k == 35 else frozenset()) for k in range(60)]
    rep = combine(photos, CFG)
    assert rep.lamps_out == []
    assert len(rep.suspects) == 1 and rep.suspects[0].calls == 1


def test_two_lamps_out_apart_are_both_reported() -> None:
    rep = combine([photo(k, out={20, 30}) for k in range(80)], CFG)
    assert sorted(round(lo.at_m / SPACING) for lo in rep.lamps_out) == [20, 30]


def test_positions_from_lon_lat() -> None:
    drive = [{"lon": 10.0 + i * 1e-4, "lat": 60.0} for i in range(3)]
    at = positions(drive)
    assert at[0] == 0 and 5.5 < at[1] < 5.6 and abs(at[2] - 2 * at[1]) < 1e-6


def test_no_rows_no_scale() -> None:
    rep = combine([Photo("a", 0.0, [], None, "no row")], CFG)
    assert rep.lamps_out == [] and not np.isfinite(rep.spacing_m)
