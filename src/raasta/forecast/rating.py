"""Vectorised IRC:82 rating for forecast draws (same formula as ``stages.s08_health``)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from raasta.core.config import Config

FloatArray = NDArray[np.float64]
RATED = ("cracking", "ravelling", "potholes", "patching")


def param_rating_array(x: FloatArray, poor_above: float, good_below: float) -> FloatArray:
    """IRC:82 per-parameter rating (1.0 Poor .. 3.0 Good), truncated to one decimal."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    fair = 1.0 + (poor_above - x) / (poor_above - good_below)
    good = 2.0 + (good_below - x) / good_below
    r = np.where(x > poor_above, 1.0, np.where(x >= good_below, fair, good))
    return np.asarray(np.floor(r * 10.0 + 1e-9) / 10.0, dtype=np.float64)


def rating_norm(
    quantities: dict[str, FloatArray], cfg: Config, rated: tuple[str, ...] = RATED
) -> FloatArray:
    """``sum(w*r)/sum(w)`` over the ``rated`` parameters (default: the four observable from imagery)."""
    table = cfg.irc82.highway
    total = None
    wsum = 0.0
    for name in rated:
        spec = table[name]
        r = param_rating_array(quantities[name], spec.poor_above.value, spec.good_below.value)
        w = spec.weight.value
        total = w * r if total is None else total + w * r
        wsum += w
    assert total is not None
    return np.asarray(total / wsum, dtype=np.float64)
