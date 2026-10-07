"""Read access to a finished run for the API (PLAN §8.11; task E1).

``Repository`` is what the API depends on. ``FileRepo`` reads a run's artefacts (Parquet and GeoParquet) into memory
and answers every query from them; it is what the hosted single container uses, so the demo needs no database. A
PostGIS implementation is deferred (ADR-016): nothing in the PoC needs one, and the protocol keeps the door open.

Everything returned is plain JSON-ready Python (``None`` for missing values). Internal provenance keys are removed
again at the API layer (``api.app.public``); the repository already leaves them out where it knows them.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import mapping

from raasta.core import geo
from raasta.core.artefacts import read_artefact
from raasta.core.config import Config, Corridor
from raasta.core.run import RunManager
from raasta.fixture import default_fixture_dir
from raasta.reporting.monsoon import monsoon_summary, monsoon_timing
from raasta.stages import build_registry
from raasta.stages.s04_projection import centreline_metric

MAPILLARY_ATTRIBUTION = "© Mapillary contributors, CC BY-SA 4.0"
OSM_ATTRIBUTION = "© OpenStreetMap contributors (ODbL)"
AT_RISK_HORIZON = "12"
INTERNAL_KEYS = frozenset({"status", "rule_status", "licence_tier", "source"})


class NotFoundError(LookupError):
    """The corridor, segment, finding, plan or image does not exist."""


# --------------------------------------------------------------------------------------------
# JSON-ready values
# --------------------------------------------------------------------------------------------
def plain_dict(v: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = plain(v)
    return out


def plain(v: Any) -> Any:
    """A JSON-ready copy: NaN and NA to None, NumPy scalars and arrays to Python, timestamps to ISO text."""
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple | np.ndarray):
        return [plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, pd.Timestamp | datetime | date):
        return v.isoformat()
    return v


def records(df: pd.DataFrame, drop: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    cols = [c for c in df.columns if c != "geometry" and c not in drop and c not in INTERNAL_KEYS]
    return [{c: plain(r[c]) for c in cols} for r in df.to_dict("records")]


def loads(text: Any) -> Any:
    return (
        None if text is None or (isinstance(text, float) and math.isnan(text)) else json.loads(text)
    )


# --------------------------------------------------------------------------------------------
# the protocol
# --------------------------------------------------------------------------------------------
class Repository(Protocol):
    corridor_id: str

    def corridor(self) -> dict[str, Any]: ...
    def segments_geojson(self) -> dict[str, Any]: ...
    def segment(self, segment_id: str) -> dict[str, Any]: ...
    def findings(
        self, finding_type: str | None = None, criticality: str | None = None
    ) -> list[dict[str, Any]]: ...
    def finding(self, finding_id: str) -> dict[str, Any]: ...
    def at_risk(self, limit: int = 50) -> list[dict[str, Any]]: ...
    def frontier(self, scenario: str = "standard") -> list[dict[str, Any]]: ...
    def plans(self) -> list[dict[str, Any]]: ...
    def plan(self, plan_id: str) -> dict[str, Any]: ...
    def monsoon(self) -> dict[str, Any]: ...
    def resurvey(self) -> list[dict[str, Any]]: ...
    def image_path(self, image_id: str) -> Path: ...
    def image_detections(self, image_id: str) -> dict[str, Any]: ...
    def interventions(self, scenario: str = "standard") -> pd.DataFrame: ...
    def features(self) -> gpd.GeoDataFrame: ...
    def observations(self) -> gpd.GeoDataFrame: ...
    def register(self) -> list[dict[str, Any]]: ...
    def segment_table(self) -> pd.DataFrame: ...
    def findings_table(self) -> pd.DataFrame: ...
    def intervention_table(self, scenario: str = "standard") -> pd.DataFrame: ...
    def segment_lengths(self) -> dict[str, float]: ...
    def works(self, scenario: str = "standard") -> list[dict[str, Any]]: ...
    def sensitivity(self, scenario: str = "standard") -> list[dict[str, Any]]: ...


# --------------------------------------------------------------------------------------------
# file-backed implementation
# --------------------------------------------------------------------------------------------
class FileRepo:
    """All queries for one corridor run, answered from its artefacts."""

    def __init__(self, run_dir: Path, cfg: Config) -> None:
        self.run_dir = run_dir
        self.cfg = cfg
        info = json.loads((run_dir / "_run.json").read_text(encoding="utf-8"))
        self.corridor_id: str = info["corridor_id"]
        self.run_id: str = info["run_id"]
        self.corridor_cfg: Corridor = cfg.corridors[self.corridor_id]
        self._registry = build_registry()

    @classmethod
    def latest(cls, data_dir: Path, cfg: Config, corridor_id: str) -> FileRepo:
        run_id = RunManager.latest_run(data_dir, corridor_id, finished=True)
        if run_id is None:
            raise NotFoundError(f"no finished run for corridor {corridor_id}")
        return cls(data_dir / "runs" / run_id, cfg)

    def _read(self, name: str) -> pd.DataFrame:
        stage_dir = self.run_dir / self._registry.producer(name).dirname
        return read_artefact(name, stage_dir)

    # -- cached tables ---------------------------------------------------------------------------
    @cached_property
    def _centreline(self) -> gpd.GeoDataFrame:
        df = self._read("centreline")
        assert isinstance(df, gpd.GeoDataFrame)
        return df

    @cached_property
    def _line(self) -> tuple[Any, Any]:
        return centreline_metric(self._centreline)

    @cached_property
    def _segments(self) -> gpd.GeoDataFrame:
        df = self._read("segments")
        assert isinstance(df, gpd.GeoDataFrame)
        return df.set_index("segment_id", drop=False).rename_axis(None)

    @cached_property
    def _distress(self) -> pd.DataFrame:
        return self._read("segment_distress").set_index("segment_id", drop=False).rename_axis(None)

    @cached_property
    def _drainage(self) -> pd.DataFrame:
        return self._read("segment_drainage")

    @cached_property
    def _forecast(self) -> pd.DataFrame:
        return self._read("forecast")

    @cached_property
    def _findings(self) -> pd.DataFrame:
        return self._read("findings").set_index("finding_id", drop=False).rename_axis(None)

    @cached_property
    def _requirements(self) -> pd.DataFrame:
        return self._read("requirements").set_index("req_id", drop=False).rename_axis(None)

    @cached_property
    def _observations(self) -> gpd.GeoDataFrame:
        df = self._read("observations")
        assert isinstance(df, gpd.GeoDataFrame)
        return df

    @cached_property
    def _features(self) -> gpd.GeoDataFrame:
        df = self._read("geometry_features")
        assert isinstance(df, gpd.GeoDataFrame)
        return df

    @cached_property
    def _plans(self) -> pd.DataFrame:
        return self._read("plans").set_index("plan_id", drop=False).rename_axis(None)

    @cached_property
    def _blur(self) -> pd.DataFrame:
        return self._read("blur_log").set_index("image_id", drop=False).rename_axis(None)

    def interventions(self, scenario: str = "standard") -> pd.DataFrame:
        if scenario not in ("standard", "pre_monsoon"):
            raise NotFoundError(f"unknown scenario {scenario}")
        return self._read("interventions" if scenario == "standard" else "interventions_monsoon")

    def features(self) -> gpd.GeoDataFrame:
        return self._features

    def observations(self) -> gpd.GeoDataFrame:
        return self._observations

    def register(self) -> list[dict[str, Any]]:
        """Everything the detectors found and the pipeline placed on the road: one row per distress or asset, in order
        of chainage, with its position, size, confidence, how many photos saw it and the best photo."""
        o = self._observations.sort_values(["chainage_m", "obs_id"])
        rows: list[dict[str, Any]] = []
        for r in o.itertuples():
            rows.append({
                "obs_id": r.obs_id, "kind": r.kind, "class_name": r.class_name, "chainage_m": float(r.chainage_m),
                "side": r.side if isinstance(r.side, str) else None, "lon": float(r.geometry.x), "lat": float(r.geometry.y),
                "segment_id": self._segment_of(float(r.chainage_m)),
                "extent_m2": None if pd.isna(r.extent_m2) else float(r.extent_m2),
                "extent_lo_m2": None if pd.isna(r.extent_lo_m2) else float(r.extent_lo_m2),
                "extent_hi_m2": None if pd.isna(r.extent_hi_m2) else float(r.extent_hi_m2),
                "n_views": int(r.n_views), "confidence": float(r.mean_score), "image_id": r.best_image_id,
                "sign_type": r.sign_type if isinstance(r.sign_type, str) else None,
            })  # fmt: skip
        return rows

    def segment_table(self) -> pd.DataFrame:
        """Segments with their rating, quantities, drainage states and 12-month risk (one row each)."""
        s = pd.DataFrame(self._segments.drop(columns="geometry")).reset_index(drop=True)
        d = self._distress.drop(columns=["segment_id"]).reset_index(drop=True)
        out = pd.concat([s, d], axis=1)
        p2 = self._p_below_2()
        out["p_below_2_12m"] = out["segment_id"].map(p2)
        drains = {sid: self._drain_states(sid) for sid in out["segment_id"]}
        out["drain_left"] = out["segment_id"].map(lambda sid: drains[sid].get("L"))
        out["drain_right"] = out["segment_id"].map(lambda sid: drains[sid].get("R"))
        return out

    def findings_table(self) -> pd.DataFrame:
        out: pd.DataFrame = self._findings.reset_index(drop=True)
        return out

    def intervention_table(self, scenario: str = "standard") -> pd.DataFrame:
        """Candidate works with where they are: ``ch_from_m``, ``ch_to_m`` and ``side`` (finding works only)."""
        iv = self.interventions(scenario).copy()
        seg = self._segments
        f = self._findings
        req = self._requirements
        ch_from: list[float] = []
        ch_to: list[float] = []
        side: list[str | None] = []
        finding_ch: dict[str, float] = {str(k): float(v) for k, v in f["chainage_m"].items()}
        finding_req: dict[str, Any] = {str(k): v for k, v in f["req_id"].items()}
        for r in iv.itertuples():
            if r.target_type == "segment":
                ch_from.append(float(seg.at[r.target_id, "ch_start_m"]))
                ch_to.append(float(seg.at[r.target_id, "ch_end_m"]))
                side.append(None)
            else:
                ch = finding_ch[str(r.target_id)]
                ch_from.append(ch)
                ch_to.append(ch)
                rq = finding_req.get(str(r.target_id))
                side.append(
                    str(req.at[rq, "side"]) if isinstance(rq, str) and rq in req.index else None
                )
        return iv.assign(
            ch_from_m=ch_from, ch_to_m=ch_to, side=pd.Series(side, index=iv.index, dtype=object)
        )

    def segment_lengths(self) -> dict[str, float]:
        s = self._segments
        return dict(zip(s["segment_id"], s["ch_end_m"] - s["ch_start_m"], strict=True))

    # -- helpers ---------------------------------------------------------------------------------
    def _lonlat_at(self, chainage_m: float) -> tuple[float, float]:
        line, crs = self._line
        p = geo.point_at(line, min(max(float(chainage_m), 0.0), line.length))
        lon, lat = geo.xy_to_lonlat(crs, p.x, p.y)
        return float(lon), float(lat)

    def _segment_of(self, chainage_m: float) -> str | None:
        s = self._segments
        hit = s[(s["ch_start_m"] <= chainage_m) & (chainage_m < s["ch_end_m"])]
        return str(hit.index[0]) if len(hit) else None

    def _drain_states(self, segment_id: str) -> dict[str, str]:
        d = self._drainage[self._drainage["segment_id"] == segment_id]
        return {str(r.side): str(r.state) for r in d.itertuples()}

    def _p_below_2(self) -> dict[str, float]:
        f = self._forecast[self._forecast["horizon_label"] == AT_RISK_HORIZON]
        return dict(zip(f["segment_id"], f["p_below_2"], strict=True))

    # -- queries ---------------------------------------------------------------------------------
    def corridor(self) -> dict[str, Any]:
        c = self._centreline.iloc[0]
        d = self._distress
        rated = d[d["band"].notna()]
        f = self._findings
        images = self._read("images")
        kept = images[images["image_id"].isin(self._blur.index)]
        captured = pd.to_datetime(kept["captured_at"], utc=True)
        return plain_dict({
            "id": self.corridor_id, "name": self.corridor_cfg.name, "run_id": self.run_id,
            "length_km": float(c["length_m"]) / 1000.0, "highway_class": c["highway_class"], "lanes": c["lanes"],
            "carriageway_width_m": c["carriageway_width_m"], "as_of_date": self.corridor_cfg.as_of_date,
            "lighting": self.corridor_cfg.lighting,
            "geometry": mapping(self._centreline.geometry.iloc[0]),
            "segments": {"total": len(d), "assessable": int(self._segments["assessable"].sum()),
                         "bands": {str(k): int(v) for k, v in rated["band"].value_counts().items()}},
            "findings": {str(k): int(v) for k, v in f["finding_type"].value_counts().items()},
            "imagery": {"frames": len(kept), "sequences": int(kept["sequence_id"].nunique()),
                        "first_capture": captured.min() if len(kept) else None, "last_capture": captured.max() if len(kept) else None,
                        "kind": self.corridor_cfg.imagery},
            "attribution": ([MAPILLARY_ATTRIBUTION] if self.corridor_cfg.imagery == "mapillary" else [])
            + ([self.corridor_cfg.imagery_credit] if self.corridor_cfg.imagery_credit else []) + [OSM_ATTRIBUTION],
        })  # fmt: skip

    def segments_geojson(self) -> dict[str, Any]:
        s, d, p2 = self._segments, self._distress, self._p_below_2()
        feats = []
        for sid, row in s.iterrows():
            dr = d.loc[sid]
            feats.append({
                "type": "Feature", "geometry": mapping(row.geometry),
                "properties": plain({
                    "segment_id": sid, "ch_start_m": row["ch_start_m"], "ch_end_m": row["ch_end_m"],
                    "assessable": bool(row["assessable"]), "coverage_frac": row["coverage_frac"],
                    "band": dr["band"], "rating": dr["rating_irc_norm"], "rating_lo": dr["rating_lo"], "rating_hi": dr["rating_hi"],
                    "p_below_2_12m": p2.get(sid), "drainage": self._drain_states(str(sid)),
                }),
            })  # fmt: skip
        return {"type": "FeatureCollection", "features": feats}

    def segment(self, segment_id: str) -> dict[str, Any]:
        if segment_id not in self._segments.index:
            raise NotFoundError(f"segment {segment_id}")
        s, d = self._segments.loc[segment_id], self._distress.loc[segment_id]
        lo, hi = float(s["ch_start_m"]), float(s["ch_end_m"])
        obs = self._observations
        here = obs[(obs["chainage_m"] >= lo) & (obs["chainage_m"] < hi)]
        fc = self._forecast[self._forecast["segment_id"] == segment_id].sort_values("horizon_m")
        params = loads(d["rating_params"]) or {}
        return plain_dict({
            "segment_id": segment_id, "ch_start_m": lo, "ch_end_m": hi, "geometry": mapping(s.geometry),
            "assessable": bool(s["assessable"]), "coverage_frac": s["coverage_frac"],
            "rating": {"value": d["rating_irc_norm"], "published": d["rating_irc_published"], "lo": d["rating_lo"],
                       "hi": d["rating_hi"], "band": d["band"], "parameters_assessed": d["n_params_assessed"],
                       "parameters": params},
            "quantities_pct": {p: {"value": d[f"{p}_pct"], "lo": d[f"{p}_lo"], "hi": d[f"{p}_hi"]}
                               for p in ("cracking", "ravelling", "potholes", "patching")},
            "edge_break_m": d["edge_break_m"],
            "forecast": records(fc.drop(columns=["segment_id"])),
            "drainage": self._drain_states(segment_id),
            "observations": records(here.sort_values("chainage_m")),
            "evidence_image_ids": list(dict.fromkeys(here["best_image_id"]))[:12],
        })  # fmt: skip

    def _finding_row(self, r: pd.Series) -> dict[str, Any]:
        lon, lat = self._lonlat_at(float(r["chainage_m"]))
        out = {k: plain(r[k]) for k in r.index if k not in INTERNAL_KEYS}
        out["segment_id"] = self._segment_of(float(r["chainage_m"]))
        out["lon"], out["lat"] = lon, lat
        return out

    def findings(
        self, finding_type: str | None = None, criticality: str | None = None
    ) -> list[dict[str, Any]]:
        f = self._findings
        if finding_type:
            f = f[f["finding_type"] == finding_type]
        if criticality:
            f = f[f["criticality"] == criticality]
        return [
            self._finding_row(r) for _, r in f.sort_values(["chainage_m", "finding_id"]).iterrows()
        ]

    def finding(self, finding_id: str) -> dict[str, Any]:
        if finding_id not in self._findings.index:
            raise NotFoundError(f"finding {finding_id}")
        r = self._findings.loc[finding_id]
        assert isinstance(r, pd.Series)
        out = self._finding_row(r)
        req_id = r["req_id"]
        if isinstance(req_id, str) and req_id in self._requirements.index:
            q = self._requirements.loc[req_id]
            out["requirement"] = {k: plain(q[k]) for k in q.index if k not in INTERNAL_KEYS}
        return out

    def at_risk(self, limit: int = 50) -> list[dict[str, Any]]:
        f = self._forecast[self._forecast["horizon_label"] == AT_RISK_HORIZON]
        f = f.sort_values(
            ["p_below_2", "rating_p50", "segment_id"], ascending=[False, True, True]
        ).head(limit)
        d = self._distress
        return [
            plain_dict({"segment_id": r.segment_id, "ch_start_m": self._segments.loc[r.segment_id, "ch_start_m"],
                   "rating_now": d.at[str(r.segment_id), "rating_irc_norm"], "rating_12m_p50": r.rating_p50,
                   "rating_12m_p10": r.rating_p10, "rating_12m_p90": r.rating_p90, "p_below_2_12m": r.p_below_2})
            for r in f.itertuples()
        ]  # fmt: skip

    def frontier(self, scenario: str = "standard") -> list[dict[str, Any]]:
        fr = self._read("frontier")
        if scenario not in set(fr["scenario"]):
            raise NotFoundError(f"scenario {scenario}")
        return records(fr[fr["scenario"] == scenario].sort_values("budget_inr"))

    @staticmethod
    def _plan_doc(r: pd.Series) -> dict[str, Any]:
        params = loads(r["params"]) or {}
        params["outcome"] = params.pop(
            "status", None
        )  # the optimiser's status, renamed: 'status' is reserved
        return plain_dict({
            "plan_id": r["plan_id"], "scenario": r["scenario"], "budget_inr": r["budget_inr"], "params": params,
            "selected_iv_ids": r["selected_iv_ids"], "totals": loads(r["totals"]), "deferred": loads(r["deferred"]),
            "deferred_cost_of_waiting": loads(r["deferred_cost_of_waiting"]),
        })  # fmt: skip

    def plans(self) -> list[dict[str, Any]]:
        return [
            self._plan_doc(r)
            for _, r in self._plans.sort_values(["scenario", "budget_inr"]).iterrows()
        ]

    def plan(self, plan_id: str) -> dict[str, Any]:
        if plan_id not in self._plans.index:
            raise NotFoundError(f"plan {plan_id}")
        r = self._plans.loc[plan_id]
        assert isinstance(r, pd.Series)
        return self._plan_doc(r)

    def monsoon(self) -> dict[str, Any]:
        r = self._read("monsoon_readiness")
        iv = self.interventions("pre_monsoon")
        as_of = (
            date.fromisoformat(self.corridor_cfg.as_of_date)
            if self.corridor_cfg.as_of_date
            else date.today()
        )
        return plain_dict({
            "timing": monsoon_timing(as_of, self.cfg),
            "summary": monsoon_summary(r, iv, self.segment_lengths()),
            "hotspots": records(r[r["hotspot"]]),
        })  # fmt: skip

    def works(self, scenario: str = "standard") -> list[dict[str, Any]]:
        """Candidate works with location, cost, benefit and cost of waiting (``interventions`` plus chainage)."""
        desc = {t.code: t.description for t in self.cfg.treatments.treatments}
        iv = self.intervention_table(scenario)
        iv = iv.assign(treatment_description=iv["treatment_code"].map(desc)).sort_values(
            ["ch_from_m", "iv_id"]
        )
        return records(iv)

    def sensitivity(self, scenario: str = "standard") -> list[dict[str, Any]]:
        sens = self._read("sensitivity")
        if scenario not in set(sens["scenario"]):
            raise NotFoundError(f"scenario {scenario}")
        return records(sens[sens["scenario"] == scenario])

    def resurvey(self) -> list[dict[str, Any]]:
        out = records(self._read("resurvey"))
        for r in out:  # the first segment the stretch touches, for "show on map"
            r["segment_id"] = self._segment_of(float(r["ch_start_m"]))
        return out

    @cached_property
    def _detections(self) -> pd.DataFrame:
        return self._read("detections")

    @cached_property
    def _images(self) -> pd.DataFrame:
        return self._read("images").set_index("image_id", drop=False).rename_axis(None)

    def image_detections(self, image_id: str) -> dict[str, Any]:
        """Boxes on a served frame (for drawing on the blurred image), with sign types where known."""
        if image_id not in self._blur.index:
            raise NotFoundError(f"image {image_id}")
        im = self._images.loc[image_id]
        det = self._detections[self._detections["image_id"] == image_id]
        crops = self._read("crop_labels")
        types = dict(
            zip(
                crops.loc[crops["classifier"] == "C", "det_id"],
                crops.loc[crops["classifier"] == "C", "label"],
                strict=True,
            )
        )
        boxes = [
            {"det_id": r.det_id, "class_name": r.class_name, "score": r.score, "x1": r.x1, "y1": r.y1, "x2": r.x2,
             "y2": r.y2, "sign_type": types.get(r.det_id)}
            for r in det.sort_values(["score", "det_id"], ascending=[False, True]).itertuples()
        ]  # fmt: skip
        return plain_dict({"image_id": image_id, "width": im["width"], "height": im["height"],
                           "captured_at": im["captured_at"], "boxes": boxes})  # fmt: skip

    def image_path(self, image_id: str) -> Path:
        """The blurred copy of a frame; raw frames are never returned."""
        if image_id not in self._blur.index:
            raise NotFoundError(f"image {image_id}")
        text = str(self._blur.loc[image_id, "blurred_path"])
        if text.startswith("fixture://"):
            root = default_fixture_dir().resolve()
            path = (default_fixture_dir() / text.removeprefix("fixture://")).resolve()
        else:
            root = (
                self.run_dir / self._registry.producer("blur_log").dirname / "images_blurred"
            ).resolve()
            # stored relative to the run folder (older runs stored absolute paths)
            path = (Path(text) if Path(text).is_absolute() else self.run_dir / text).resolve()
        if root not in path.parents or not path.is_file():
            raise NotFoundError(f"image {image_id}")
        return path
