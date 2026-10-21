"""One survey (a finished pipeline run) as the tables works verification reads.

``Survey`` holds plain tables, so tests and other callers can build one without a run on disk; ``load_survey`` fills
it from a run directory through the pipeline's own artefact readers (contracts are validated on read).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import LineString

from raasta.core import geo
from raasta.core.artefacts import read_artefact
from raasta.core.config import Config

Interval = tuple[float, float]


@dataclass(eq=False)
class Survey:
    """The artefacts of one run that verification needs.

    ``observations``, ``segments``, ``segment_distress``, ``segment_drainage`` and ``images_qc`` follow the
    contracts of the same names (``docs/contracts.md``). The plan tables (``interventions``, ``plans``,
    ``findings``, ``requirements``) are needed only to build the works list from this survey's plan.
    """

    name: str
    centreline: gpd.GeoDataFrame
    observations: pd.DataFrame
    segments: pd.DataFrame
    segment_distress: pd.DataFrame
    segment_drainage: pd.DataFrame
    images_qc: pd.DataFrame
    captured_from: pd.Timestamp | None = None
    captured_to: pd.Timestamp | None = None
    #: detector classes this survey cannot see (untrained, or everything but signs at night)
    blind: frozenset[str] = frozenset()
    corridor_id: str | None = None
    #: the camera most of the kept images came from ("GoPro HERO13 Black, 1920x1080"); None when unknown
    camera: str | None = None
    interventions: dict[str, pd.DataFrame] = field(default_factory=dict)  # by scenario
    plans: pd.DataFrame | None = None
    findings: pd.DataFrame | None = None
    requirements: pd.DataFrame | None = None

    @cached_property
    def _metric(self) -> tuple[LineString, pyproj.CRS]:
        lon, lat = np.asarray(self.centreline.geometry.iloc[0].coords, dtype=float).T
        crs = geo.metric_crs(float(lon[0]), float(lat[0]))
        x, y = geo.lonlat_to_xy(crs, lon, lat)
        return LineString(np.column_stack([x, y])), crs

    @property
    def line(self) -> LineString:
        """The centreline in metres (its own UTM zone)."""
        return self._metric[0]

    @property
    def crs(self) -> pyproj.CRS:
        return self._metric[1]

    @property
    def length_m(self) -> float:
        return float(self.line.length)

    @cached_property
    def sign_types_known(self) -> bool:
        """Whether this survey's signs carry a type (decided from the data, as in S13)."""
        o = self.observations
        signs = o[o["class_name"] == "traffic_sign"]
        return bool(len(signs)) and bool(signs["sign_type"].notna().any())

    def imaged_with(self, z_min: float, z_max: float) -> dict[str, list[Interval]]:
        """Chainage ranges the kept images looked at, per travel direction relative to the centreline (the S13
        rule: each image sees the road from ``z_min`` to ``z_max`` metres ahead)."""
        key = (z_min, z_max)
        cache: dict[tuple[float, float], dict[str, list[Interval]]] = self.__dict__.setdefault(
            "_imaged_cache", {}
        )
        if key not in cache:
            q = self.images_qc
            k = q[q["keep"].astype(bool) & q["chainage_m"].notna()]
            delta = k["heading_delta_deg"].astype(float).fillna(0.0)
            fwd = k.loc[delta < 90.0, "chainage_m"].astype(float).tolist()
            bwd = k.loc[delta >= 90.0, "chainage_m"].astype(float).tolist()
            cache[key] = {
                "forward": merge_intervals([(c + z_min, c + z_max) for c in fwd]),
                "backward": merge_intervals([(c - z_max, c - z_min) for c in bwd]),
            }
        return cache[key]

    def lonlat_at(self, chainage_m: np.ndarray) -> np.ndarray:
        """WGS84 lon/lat of centreline points at the given chainages (clamped to the line), shape (n, 2)."""
        xy = geo.points_at(self.line, np.asarray(chainage_m, dtype=float))
        lon, lat = geo.xy_to_lonlat(self.crs, xy[:, 0], xy[:, 1])
        return np.column_stack([lon, lat])

    def locate_lonlat(self, lonlat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Chainage, unsigned offset and side (-1 left, +1 right) of WGS84 points on this survey's centreline."""
        pts = np.asarray(lonlat, dtype=float).reshape(-1, 2)
        x, y = geo.lonlat_to_xy(self.crs, pts[:, 0], pts[:, 1])
        return geo.locate_many(self.line, np.atleast_1d(x), np.atleast_1d(y))


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def coverage(lo: float, hi: float, intervals: list[Interval]) -> float:
    """Share of ``[lo, hi]`` inside the intervals (a point: 1 when inside, else 0). Same rule as S13."""
    if hi - lo <= 1e-9:
        return 1.0 if any(a <= lo <= b for a, b in intervals) else 0.0
    covered = sum(max(0.0, min(hi, b) - max(lo, a)) for a, b in intervals)
    return min(1.0, covered / (hi - lo))


def camera_name(images: pd.DataFrame) -> str | None:
    """The most common camera of an ``images`` table: make and model when the source records them, else the
    source; always with the frame size, which tells two unnamed dashcams apart."""
    if images.empty:
        return None

    def one(r: pd.Series) -> str:
        name = " ".join(
            str(r[c]) for c in ("make", "model") if isinstance(r[c], str) and r[c].strip()
        )
        return f"{name or str(r['source'])}, {int(r['width'])}x{int(r['height'])}"

    return str(images.apply(one, axis=1).value_counts().index[0])


# --------------------------------------------------------------------------------------------
# loading a run from disk
# --------------------------------------------------------------------------------------------
_REQUIRED = (
    "centreline",
    "observations",
    "segments",
    "segment_distress",
    "segment_drainage",
    "images_qc",
)
_OPTIONAL = ("interventions", "interventions_monsoon", "plans", "findings", "requirements")


def load_survey(run_dir: Path, cfg: Config) -> Survey:
    """Read a finished run. The plan tables are optional (a re-survey need not have run S12-S15)."""
    from raasta.models.registry import blind_classes
    from raasta.stages import build_registry

    run_dir = Path(run_dir)
    meta_path = run_dir / "_run.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"not a run directory (no _run.json): {run_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    corridor_id = str(meta["corridor_id"])
    registry = build_registry()

    def read(name: str) -> pd.DataFrame:
        return read_artefact(name, run_dir / registry.producer(name).dirname)

    tables = {name: read(name) for name in _REQUIRED}
    optional: dict[str, pd.DataFrame] = {}
    for name in _OPTIONAL:
        try:
            optional[name] = read(name)
        except FileNotFoundError:
            continue

    corridor = cfg.corridors.get(corridor_id)
    if corridor is None:
        raise KeyError(
            f"corridor {corridor_id!r} of run {run_dir.name} is not configured; pass the folder of uploaded "
            "corridors (data/corridors) when loading the config"
        )
    blind = blind_classes(cfg, corridor.imagery, corridor.lighting)

    qc = tables["images_qc"]
    kept = set(qc.loc[qc["keep"].astype(bool), "image_id"])
    captured_from = captured_to = None
    camera = None
    try:
        images = read("images")
        mine = images[images["image_id"].isin(kept)]
        when = pd.to_datetime(mine["captured_at"], utc=True)
        if len(when):
            captured_from, captured_to = when.min(), when.max()
        camera = camera_name(mine)
    except FileNotFoundError:
        pass

    centreline = tables["centreline"]
    assert isinstance(centreline, gpd.GeoDataFrame)
    interventions = {"standard": optional["interventions"]} if "interventions" in optional else {}
    if "interventions_monsoon" in optional:
        interventions["pre_monsoon"] = optional["interventions_monsoon"]
    return Survey(
        name=str(meta.get("run_id", run_dir.name)),
        centreline=centreline,
        observations=pd.DataFrame(tables["observations"]),
        segments=pd.DataFrame(tables["segments"]),
        segment_distress=tables["segment_distress"],
        segment_drainage=tables["segment_drainage"],
        images_qc=qc,
        captured_from=captured_from,
        captured_to=captured_to,
        blind=blind,
        corridor_id=corridor_id,
        camera=camera,
        interventions=interventions,
        plans=optional.get("plans"),
        findings=optional.get("findings"),
        requirements=optional.get("requirements"),
    )
