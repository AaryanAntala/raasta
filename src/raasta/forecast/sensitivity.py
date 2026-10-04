"""One-at-a-time sensitivity (tornado) of the 12-month rating to each uncertain input (PLAN §8.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from raasta.core.config import Config
from raasta.forecast.montecarlo import PARAMS, ForecastInputs, prior_quantile, simulate

DRAWS = 300


def tornado(inp: ForecastInputs, cfg: Config, seed: int, horizon: str = "12") -> pd.DataFrame:
    """Corridor-mean rating at ``horizon`` with each input at its prior 10th and 90th percentile.

    All other inputs are held at their prior medians, so the bars show each input's own effect.
    Returns one row per input sorted by the size of the effect.
    """
    hc = inp.highway_class
    base = {name: prior_quantile(name, 0.5, cfg, hc) for name in PARAMS}

    def mean_rating(fixed: dict[str, float]) -> float:
        rng = np.random.default_rng(seed)
        sim = simulate(inp, cfg, rng, draws=DRAWS, fixed=fixed)
        return float(sim.rating[horizon].mean())

    rows = []
    centre = mean_rating(base)
    for name in PARAMS:
        lo_v, hi_v = prior_quantile(name, 0.1, cfg, hc), prior_quantile(name, 0.9, cfg, hc)
        r_lo = mean_rating({**base, name: lo_v})
        r_hi = mean_rating({**base, name: hi_v})
        rows.append(
            {
                "input": name,
                "value_p10": lo_v,
                "value_p90": hi_v,
                "rating_at_p10": r_lo,
                "rating_at_p90": r_hi,
                "swing": abs(r_hi - r_lo),
                "centre": centre,
            }
        )
    return pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
