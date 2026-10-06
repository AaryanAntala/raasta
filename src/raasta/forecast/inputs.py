"""Build forecast inputs from the segment artefacts (shared by S10 and S14)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from raasta.core.config import Config, Corridor
from raasta.forecast.horizons import horizon_table, monsoon_horizons
from raasta.forecast.montecarlo import ForecastInputs
from raasta.forecast.rating import RATED

MONTHS_PER_YEAR = 12.0


def as_of_date(corridor: Corridor, cfg: Config) -> date:
    """The date the survey state refers to: corridor setting, else pipeline setting, else today."""
    text = corridor.as_of_date or cfg.pipeline.as_of_date
    return date.fromisoformat(text) if text else date.today()


def build_inputs(
    distress: pd.DataFrame,
    drainage: pd.DataFrame,
    centreline: pd.DataFrame,
    as_of: date,
    cfg: Config,
    mmp: float | None = None,
) -> tuple[ForecastInputs, dict[str, int]]:
    """Inputs for the assessable segments and the ``label -> months`` table of horizons."""
    d = distress[distress["rating_irc_norm"].notna()].reset_index(drop=True)
    fo = cfg.forecast
    monsoon = monsoon_horizons(as_of, fo.monsoon.onset_month, fo.monsoon.end_month)
    table = horizon_table(fo.horizons_months, monsoon)
    horizons_m = dict(table)
    drain = drainage.set_index(["segment_id", "side"])
    df = np.zeros(len(d))
    unknown = np.zeros(len(d), dtype=bool)
    for i, sid in enumerate(d["segment_id"]):
        rows = [drain.loc[(sid, s)] for s in ("L", "R") if (sid, s) in drain.index]
        visible = [r for r in rows if r["state"] != "not_visible"]
        if visible:
            df[i] = max(float(r["df_hdm4"]) for r in visible)  # the worse side drives moisture
        else:
            df[i], unknown[i] = fo.drainage_df["not_visible"].value, True
    inp = ForecastInputs(
        segment_ids=d["segment_id"].tolist(),
        cracking=d["cracking_pct"].to_numpy(dtype=float),
        ravelling=d["ravelling_pct"].to_numpy(dtype=float),
        potholes=d["potholes_pct"].to_numpy(dtype=float),
        patching=d["patching_pct"].to_numpy(dtype=float),
        drainage_df=df,
        drainage_unknown=unknown,
        highway_class=str(centreline["highway_class"].iloc[0]),
        mmp=fo.mmp_fallback_mm_per_month.value if mmp is None else mmp,
        horizons_years={label: m / MONTHS_PER_YEAR for label, m in table},
        rated=tuple(q for q in RATED if len(d) == 0 or d[f"{q}_pct"].notna().any()),
    )
    return inp, horizons_m
