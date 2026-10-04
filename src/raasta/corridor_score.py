"""Corridor scoring and selection (PLAN §4.2, §8.1; task B3).

For each candidate road the scorer builds the centreline from OSM, asks Mapillary for images along it
and marks every 10 m bin as covered when a usable image was taken close to it: a perspective image
captured since ``qc.min_capture_year`` whose heading is within ``qc.max_heading_delta_deg`` of the road
bearing there. The headline figure is the longest stretch in which at least ``min_covered_frac`` of the
bins are covered, because the PoC needs one contiguous corridor of 15 km or more.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field
from shapely.geometry import LineString

from raasta.core import geo
from raasta.core.config import Config, Corridor, OsmRef
from raasta.sources.mapillary import ATTRIBUTION as MAPILLARY_ATTRIBUTION
from raasta.sources.mapillary import ImageSource, cached_listing
from raasta.sources.osm import ATTRIBUTION as OSM_ATTRIBUTION
from raasta.sources.osm import OsmCorridor, load_corridor
from raasta.stages.s04_projection import centreline_metric
from raasta.stages.s11_geometry import build_features

log = logging.getLogger(__name__)


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    ref: str
    start_lonlat: tuple[float, float]
    end_lonlat: tuple[float, float]
    highway_class: str = "trunk"
    note: str = ""

    def corridor(self) -> Corridor:
        osm = OsmRef(ref=self.ref, start_lonlat=self.start_lonlat, end_lonlat=self.end_lonlat)
        return Corridor(
            id=self.id,
            name=self.name,
            imagery="mapillary",
            highway_class=self.highway_class,
            osm=osm,
        )


def load_candidates(path: Path) -> list[Candidate]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = [Candidate(**c) for c in data["candidates"]]
    if len({c.id for c in out}) != len(out):
        raise ValueError("duplicate candidate ids")
    return out


# --------------------------------------------------------------------------------------------
# coverage
# --------------------------------------------------------------------------------------------
def usable_images(images: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Perspective images with a heading, captured since ``qc.min_capture_year``."""
    if images.empty:
        return images.reset_index(drop=True)
    qc = cfg.pipeline.qc
    ok = (
        ~images["camera_type"].isin(qc.reject_camera_types)
        & images["heading_deg"].notna()
        & images["lon"].notna()
        & (images["captured_at"].dt.year >= qc.min_capture_year)
    )
    return images[ok].reset_index(drop=True)


def covered_bins(
    line: LineString, crs: Any, images: pd.DataFrame, cfg: Config
) -> tuple[np.ndarray, int]:
    """Boolean coverage per bin along ``line`` and the number of images that contributed."""
    sc = cfg.pipeline.scoring
    n_bins = max(1, int(np.ceil(line.length / sc.bin_m)))
    covered = np.zeros(n_bins, dtype=bool)
    if images.empty:
        return covered, 0
    x, y = geo.lonlat_to_xy(crs, images["lon"].to_numpy(float), images["lat"].to_numpy(float))
    chainage, offset, _ = geo.locate_many(line, x, y)
    bearing = geo.bearings_deg(line, chainage)
    heading = images["heading_deg"].to_numpy(float)
    diff = np.abs((heading - bearing + 180.0) % 360.0 - 180.0)
    reach = sc.image_distance_m
    ok = (offset <= reach) & (diff <= cfg.pipeline.qc.max_heading_delta_deg)
    along = np.sqrt(
        np.clip(reach**2 - offset**2, 0.0, None)
    )  # how far along the road the image reaches
    for c, a in zip(chainage[ok], along[ok], strict=True):
        lo = max(0, int(np.floor((c - a) / sc.bin_m)))
        hi = min(n_bins, int(np.floor((c + a) / sc.bin_m)) + 1)
        covered[lo:hi] = True
    return covered, int(ok.sum())


def longest_run(covered: np.ndarray) -> int:
    """Length in bins of the longest run of covered bins."""
    best = cur = 0
    for v in covered:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def longest_stretch(covered: np.ndarray, min_frac: float) -> tuple[int, int]:
    """``(start_bin, n_bins)`` of the longest stretch with at least ``min_frac`` of its bins covered."""
    prefix = np.concatenate([[0.0], np.cumsum(covered.astype(float) - min_frac)])
    stack: list[int] = []
    for i, p in enumerate(prefix):  # candidate starts: strictly decreasing prefix minima
        if not stack or p < prefix[stack[-1]]:
            stack.append(i)
    best = (0, 0)
    for j in range(len(prefix) - 1, -1, -1):
        while stack and prefix[stack[-1]] <= prefix[j] + 1e-12:
            i = stack.pop()
            if j - i > best[1]:
                best = (i, j - i)
    return best


def best_window(covered: np.ndarray, n_bins: int) -> tuple[int, float]:
    """Start bin and covered share of the best window of ``n_bins`` (the whole road if shorter)."""
    n_bins = max(1, min(n_bins, len(covered)))
    csum = np.concatenate([[0], np.cumsum(covered)])
    share = (csum[n_bins:] - csum[: len(csum) - n_bins]) / n_bins
    k = int(np.argmax(share))
    return k, float(share[k])


# --------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------
@dataclass
class CandidateScore:
    id: str
    name: str
    note: str = ""
    status: str = "ok"  # ok | no_route | no_images | error
    message: str = ""
    length_km: float = 0.0
    n_images: int = 0
    n_usable: int = 0
    n_matching: int = 0
    covered_pct: float = 0.0
    longest_run_km: float = 0.0
    stretch_km: float = 0.0
    stretch_from_km: float = 0.0
    stretch_covered_pct: float = 0.0
    window_pct: dict[str, float] = field(default_factory=dict)
    capture_years: dict[str, int] = field(default_factory=dict)
    makes: dict[str, int] = field(default_factory=dict)
    sequences: int = 0
    curves: int = 0
    junctions: int = 0
    water_or_bridges: int = 0
    surface: str = "unknown"
    lanes: int | None = None
    highway: str = ""
    way_ids: int = 0
    meets: dict[str, bool] = field(default_factory=dict)
    covered: list[bool] = field(default_factory=list, repr=False)

    @property
    def rank_key(self) -> tuple[float, float]:
        return (-self.stretch_km, -self.covered_pct)


def score_candidate(
    cand: Candidate,
    cfg: Config,
    source: ImageSource,
    osm_cache: Path,
    *,
    osm: OsmCorridor | None = None,
) -> CandidateScore:
    sc = cfg.pipeline.scoring
    out = CandidateScore(cand.id, cand.name, cand.note)
    try:
        osm = osm or load_corridor(cand.corridor(), cfg, osm_cache)
    except Exception as exc:
        out.status, out.message = "no_route", f"{type(exc).__name__}: {exc}"
        return out
    line, crs = centreline_metric(osm.centreline)
    row = osm.centreline.iloc[0]
    out.length_km = line.length / 1000.0
    out.lanes, out.highway, out.way_ids = (
        row.lanes,
        str(osm.features["way"]["highway"]),
        len(row.osm_way_ids),
    )
    out.surface = str(osm.features["way"].get("surface") or "unknown")

    area = osm.centreline.geometry.iloc[0].buffer(sc.buffer_deg)
    images = cached_listing(
        source,
        area,
        date(cfg.pipeline.qc.min_capture_year, 1, 1),
        sc.tile_deg,
        osm_cache.parent / "mapillary_listing",
    )
    out.n_images = len(images)
    use = usable_images(images, cfg)
    out.n_usable = len(use)
    covered, out.n_matching = covered_bins(line, crs, use, cfg)
    out.covered = covered.tolist()
    out.covered_pct = 100.0 * float(covered.mean())
    out.longest_run_km = longest_run(covered) * sc.bin_m / 1000.0
    start, length = longest_stretch(covered, sc.min_covered_frac)
    out.stretch_km = length * sc.bin_m / 1000.0
    out.stretch_from_km = start * sc.bin_m / 1000.0
    out.stretch_covered_pct = (
        100.0 * float(covered[start : start + length].mean()) if length else 0.0
    )
    for km in sc.target_lengths_km:
        _, frac = best_window(covered, round(km * 1000 / sc.bin_m))
        out.window_pct[f"{km:g}"] = 100.0 * frac
    if len(use):
        out.capture_years = {
            str(k): int(v) for k, v in sorted(Counter(use["captured_at"].dt.year).items())
        }
        out.makes = {
            str(k): int(v) for k, v in Counter(use["make"].fillna("unknown")).most_common(3)
        }
        out.sequences = int(use["sequence_id"].nunique())
    if out.n_matching == 0:
        out.status = "no_images"
        out.message = "no usable image lies within the distance and heading limits of the road"

    feats = build_features(osm.centreline, osm.features, cfg)
    lo, hi = out.stretch_from_km * 1000.0, (out.stretch_from_km + out.stretch_km) * 1000.0
    inside = feats[(feats["ch_end_m"] >= lo) & (feats["ch_start_m"] <= hi)]
    radii = [
        json.loads(a).get("radius_m", np.inf) for a in inside[inside["type"] == "curve"]["attrs"]
    ]
    out.curves = int(sum(r < sc.curve_radius_m for r in radii))
    out.junctions = int((inside["type"] == "junction").sum())
    out.water_or_bridges = int(inside["type"].isin(["bridge", "water"]).sum())
    out.meets = {f"stretch_{km:g}km": out.stretch_km >= km for km in sc.target_lengths_km} | {
        f"curves_{sc.min_curves}": out.curves >= sc.min_curves,
        f"junctions_{sc.min_junctions}": out.junctions >= sc.min_junctions,
        "bridge_or_water": out.water_or_bridges >= sc.min_water_or_bridges,
    }
    return out


def score_all(
    candidates: Sequence[Candidate], cfg: Config, source: ImageSource, osm_cache: Path
) -> list[CandidateScore]:
    scores = []
    for c in candidates:
        log.info("scoring %s", c.id)
        try:
            scores.append(score_candidate(c, cfg, source, osm_cache))
        except Exception as exc:
            scores.append(
                CandidateScore(c.id, c.name, c.note, "error", f"{type(exc).__name__}: {exc}")
            )
    return sorted(scores, key=lambda s: (s.status != "ok", *s.rank_key))


# --------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------
def render_report(
    scores: Sequence[CandidateScore], cfg: Config, generated: datetime | None = None
) -> str:
    sc = cfg.pipeline.scoring
    when = (generated or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Corridor scores",
        "",
        f"Generated {when}. Imagery: {MAPILLARY_ATTRIBUTION}. Roads: {OSM_ATTRIBUTION}.",
        "",
        f"A 10 m bin counts as covered when a perspective image captured in {cfg.pipeline.qc.min_capture_year} or later "
        f"lies within {sc.image_distance_m:g} m of it and its heading is within {cfg.pipeline.qc.max_heading_delta_deg:g} degrees "
        f"of the road bearing. The key figure is the longest stretch in which at least {sc.min_covered_frac:.0%} of bins are covered. "
        f"Targets: a stretch of {' or '.join(f'{k:g}' for k in sc.target_lengths_km)} km, at least {sc.min_curves} curves "
        f"(radius under {sc.curve_radius_m:g} m), {sc.min_junctions} junctions and {sc.min_water_or_bridges} bridge or water body inside it.",
        "",
        "| Rank | Candidate | Road km | Bins covered | Longest 80% stretch | Curves | Junctions | Bridge/water | Capture years | Result |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, s in enumerate(scores, 1):
        if s.status in ("no_route", "error"):
            lines.append(
                f"| {i} | {s.name} | - | - | - | - | - | - | - | {s.status}: {s.message[:80]} |"
            )
            continue
        years = ", ".join(f"{y} ({n})" for y, n in s.capture_years.items()) or "-"
        verdict = (
            "meets all targets"
            if s.status == "ok" and all(s.meets.values())
            else (s.message or "misses: " + ", ".join(k for k, v in s.meets.items() if not v))
        )
        lines.append(
            f"| {i} | {s.name} | {s.length_km:.1f} | {s.covered_pct:.0f}% | {s.stretch_km:.1f} km (from km {s.stretch_from_km:.1f}) "
            f"| {s.curves} | {s.junctions} | {s.water_or_bridges} | {years} | {verdict} |"
        )
    lines += ["", "## Details", ""]
    for s in scores:
        lines.append(f"### {s.name} (`{s.id}`)")
        if s.note:
            lines.append(f"- Note: {s.note}")
        if s.status in ("no_route", "error"):
            lines += [f"- {s.status}: {s.message}", ""]
            continue
        lines += [
            f"- Road: {s.length_km:.1f} km, OSM class {s.highway}, {s.way_ids} ways, lanes tag {s.lanes if s.lanes else 'missing'}, surface {s.surface}.",
            f"- Images found {s.n_images}; usable (perspective, heading known, recent) {s.n_usable}; "
            f"matching the road (distance and heading) {s.n_matching}; sequences {s.sequences}.",
            f"- Bins covered {s.covered_pct:.0f}%; longest unbroken run {s.longest_run_km:.2f} km; "
            f"longest stretch at {sc.min_covered_frac:.0%} or more: {s.stretch_km:.1f} km ({s.stretch_covered_pct:.0f}% covered).",
            "- Best window coverage: "
            + ", ".join(f"{k} km {v:.0f}%" for k, v in s.window_pct.items())
            + ".",
            "- Cameras: " + (", ".join(f"{m} ({n})" for m, n in s.makes.items()) or "-") + ".",
            "- Targets: "
            + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in s.meets.items())
            + ".",
            "",
        ]
    lines += [
        "## Reading this",
        "",
        "- Coverage says where images exist, not that the images are sharp, dry or free of glare; image quality is checked at ingest.",
        "- OSM tags (lanes, surface) are volunteer-entered and can disagree between the two carriageways of one road.",
        "- A candidate with no route means the OSM ways could not be joined between the two points given; adjust the points.",
        "",
    ]
    return "\n".join(lines)


def _plain(o: Any) -> Any:
    """JSON fallback for NumPy scalars."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"cannot serialise {type(o).__name__}")


def write_report(scores: Sequence[CandidateScore], cfg: Config, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "corridor_scores.md"
    md.write_text(render_report(scores, cfg), encoding="utf-8")
    js = out_dir / "corridor_scores.json"
    js.write_text(
        json.dumps(
            [{k: v for k, v in asdict(s).items() if k != "covered"} for s in scores],
            indent=2,
            default=_plain,
        ),
        encoding="utf-8",
    )
    return md, js
