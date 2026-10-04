"""S09 drainage state per segment and side (PLAN §8.5; task D6).

Classifier E labels each image's roadside crop (left and right). Per segment and side the state is
the score-weighted majority over the images whose camera chainage falls in the segment. With fewer
than ``MIN_IMAGES`` usable images the state is ``not_visible``. Each state maps to an HDM-4
drainage factor from ``forecast.drainage_df`` (all provisional).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from raasta.core.config import Config
from raasta.core.contracts import columns
from raasta.core.stage import RunContext, Stage

MIN_IMAGES = 3


def build_drainage(
    crops: pd.DataFrame, qc: pd.DataFrame, segments: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    df = cfg.forecast.drainage_df
    e = crops[(crops["classifier"] == "E") & crops["side"].notna()]
    kept = qc[qc["keep"] & qc["chainage_m"].notna()][["image_id", "chainage_m"]]
    e = e.merge(kept, on="image_id", how="inner")
    edges = segments["ch_start_m"].to_numpy()
    e = e.assign(
        seg_i=np.clip(
            np.searchsorted(edges, np.round(e["chainage_m"].to_numpy(), 3), side="right") - 1,
            0,
            len(segments) - 1,
        )
    )
    rows: list[dict[str, object]] = []
    for i, seg in enumerate(segments.itertuples(index=False)):
        for side in ("L", "R"):
            sub = e[(e["seg_i"] == i) & (e["side"] == side)]
            n_images = int(sub["image_id"].nunique())
            if n_images < MIN_IMAGES:
                state, conf = "not_visible", 0.0
            else:
                weight = sub.groupby("label")["score"].sum()
                state = str(weight.idxmax())
                conf = float(weight.max() / weight.sum())
            rows.append(
                {
                    "segment_id": seg.segment_id,
                    "side": side,
                    "state": state,
                    "confidence": conf,
                    "n_images": n_images,
                    "df_hdm4": df[state].value,
                }
            )
    return pd.DataFrame(rows)[[c.name for c in columns("segment_drainage")]]


class Drainage(Stage):
    id: ClassVar[str] = "S09"
    name: ClassVar[str] = "drainage"
    inputs: ClassVar[tuple[str, ...]] = ("crop_labels", "images_qc", "segments")
    outputs: ClassVar[tuple[str, ...]] = ("segment_drainage",)
    config_sections: ClassVar[tuple[str, ...]] = ("forecast", "taxonomy")

    def run(self, ctx: RunContext) -> None:
        out = build_drainage(
            ctx.read("crop_labels"),
            ctx.read("images_qc"),
            pd.DataFrame(ctx.read("segments")),
            ctx.cfg,
        )
        ctx.write("segment_drainage", out)
