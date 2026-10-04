"""S05 observation de-duplication (PLAN §8.5; task D3).

Many detections of the same physical object (seen in several images) become one observation.
Clustering is single-linkage on (chainage, signed offset) per class. Ground objects use
``dedup.distress_eps_m``; upright assets use ``dedup.asset_eps_m``. Known behaviour (documented in
tests): two real objects closer than eps merge into one.

Representative view of a cluster: a valid projection first, then an uncut one (S04 ``truncated``), then the one whose range is closest to
8 m, then the highest detector score. Position and extent come from the representative; extents are
withheld (null) if no view of the object was within the valid range (existence only).
Classifier labels (sign type, condition) are score-weighted votes over all views.
"""

from __future__ import annotations

from typing import ClassVar

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from sklearn.cluster import DBSCAN

from raasta.core.config import Config
from raasta.core.contracts import CRS_WGS84, columns
from raasta.core.stage import RunContext, Stage
from raasta.stages.s04_projection import ground_classes

BEST_RANGE_M = 8.0
LABEL_CLASSIFIERS = {"traffic_sign": ("C", "D"), "crash_barrier": (None, "D")}


def _weighted_vote(labels: pd.Series, scores: pd.Series) -> tuple[str | None, float | None]:
    if labels.empty:
        return None, None
    weight = scores.groupby(labels).sum()
    winner = str(weight.idxmax())
    return winner, float(scores[labels == winner].mean())


def build_observations(
    proj: pd.DataFrame,
    det: pd.DataFrame,
    crops: pd.DataFrame,
    cfg: Config,
    min_views_distress: int = 1,
) -> gpd.GeoDataFrame:
    """Cluster projections into observations (see module docstring).

    ``n_views`` is the number of distinct frames in a cluster; distress clusters seen in fewer than
    ``min_views_distress`` frames are dropped (multi-view confirmation; assets are exempt).
    """
    cols = [c.name for c in columns("observations")]
    d = proj.merge(
        det[["det_id", "image_id", "class_name", "model", "score"]], on="det_id", how="inner"
    )
    d = d[d["chainage_m"].notna() & d["side"].notna()].copy()
    if d.empty:
        return gpd.GeoDataFrame(
            pd.DataFrame(columns=cols), geometry=gpd.GeoSeries([], crs=CRS_WGS84), crs=CRS_WGS84
        )
    ground = ground_classes(cfg)
    # A sign placed by its size beyond the asset range (100 m away it is a dozen pixels wide) is placed too roughly
    # to merge with its closer views; the car sees it again nearer, so those views are not used.
    d = d[d["reason"] != "too_far_by_size"].copy()
    d["signed_offset"] = d["offset_m"] * d["side"].map({"R": 1.0, "L": -1.0, "C": 0.0})
    dd = cfg.pipeline.dedup

    labels = crops[crops["det_id"].notna()][["det_id", "classifier", "label", "score"]].rename(
        columns={"score": "label_score"}
    )

    reps: list[dict[str, object]] = []
    for cls, g in d.groupby("class_name", sort=True):
        eps = dd.distress_eps_m if cls in ground else dd.asset_eps_m
        pts = g[["chainage_m", "signed_offset"]].to_numpy()
        cluster = DBSCAN(eps=eps, min_samples=dd.min_samples).fit_predict(pts)
        g = g.assign(cluster=cluster)
        for _, members in g.groupby("cluster", sort=True):
            if cls in ground and members["image_id"].nunique() < min_views_distress:
                continue
            m = members.assign(
                _invalid=~members["valid"].astype(bool),
                _cut=members.get("truncated", pd.Series(False, index=members.index)).astype(
                    bool
                ),  # whole beats cut
                _range_gap=(members["range_m"] - BEST_RANGE_M).abs().fillna(1e9),
            ).sort_values(
                ["_invalid", "_cut", "_range_gap", "score", "det_id"],
                ascending=[True, True, True, False, True],
            )
            best = m.iloc[0]
            rep_valid = bool(best["valid"])
            clf = LABEL_CLASSIFIERS.get(str(cls))
            sign_type = condition = None
            cond_score = None
            if clf is not None:
                lab = labels[labels["det_id"].isin(m["det_id"])]
                if clf[0]:
                    sign_type, _ = _weighted_vote(
                        lab.loc[lab["classifier"] == clf[0], "label"],
                        lab.loc[lab["classifier"] == clf[0], "label_score"],
                    )
                condition, cond_score = _weighted_vote(
                    lab.loc[lab["classifier"] == clf[1], "label"],
                    lab.loc[lab["classifier"] == clf[1], "label_score"],
                )
            is_ground = cls in ground
            reps.append(
                {
                    "kind": "distress" if best["model"] == "A" else "asset",
                    "class_name": str(cls),
                    "chainage_m": float(best["chainage_m"]),
                    "offset_m": float(best["offset_m"]),
                    "side": str(best["side"]),
                    "extent_m2": float(best["extent_m2"]) if rep_valid and is_ground else np.nan,
                    "extent_lo_m2": float(best["extent_lo_m2"])
                    if rep_valid and is_ground
                    else np.nan,
                    "extent_hi_m2": float(best["extent_hi_m2"])
                    if rep_valid and is_ground
                    else np.nan,
                    "along_m": float(best["along_m"]) if rep_valid and is_ground else np.nan,
                    "across_m": float(best["across_m"]) if rep_valid and is_ground else np.nan,
                    "n_views": int(m["image_id"].nunique()),
                    "best_det_id": str(best["det_id"]),
                    "best_image_id": str(best["image_id"]),
                    "mean_score": float(m["score"].mean()),
                    "sign_type": sign_type,
                    "condition": condition,
                    "condition_score": cond_score,
                    "lon": float(best["lon"]),
                    "lat": float(best["lat"]),
                }
            )
    obs = (
        pd.DataFrame(reps)
        .sort_values(["chainage_m", "offset_m", "class_name"])
        .reset_index(drop=True)
    )
    obs.insert(0, "obs_id", [f"obs_{i:05d}" for i in range(len(obs))])
    geom = [Point(lo, la) for lo, la in zip(obs["lon"], obs["lat"], strict=True)]
    return gpd.GeoDataFrame(obs[cols], geometry=geom, crs=CRS_WGS84)


class Observations(Stage):
    id: ClassVar[str] = "S05"
    name: ClassVar[str] = "observations"
    inputs: ClassVar[tuple[str, ...]] = ("projections", "detections", "crop_labels")
    outputs: ClassVar[tuple[str, ...]] = ("observations",)
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline", "taxonomy", "corridors")

    def run(self, ctx: RunContext) -> None:
        obs = build_observations(
            ctx.read("projections"),
            ctx.read("detections"),
            ctx.read("crop_labels"),
            ctx.cfg,
            ctx.corridor.min_views_distress,
        )
        ctx.write("observations", obs)
