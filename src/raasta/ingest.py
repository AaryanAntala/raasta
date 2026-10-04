"""Real-imagery ingest and quality control for stage S01 (PLAN §8.2, §7; task B4).

``select_candidates`` works on the image listing alone (no downloads): it map-matches each image to the
centreline (snap distance, heading against the road bearing), puts it in a 5 m distance bin per travel
direction and ranks the images of each bin (newest capture, then Mapillary quality score, then the smallest
heading deviation). ``choose_frames`` then downloads the best image of each bin and checks its pixels
(sharpness by Laplacian variance, darkness by mean luminance), falling back to the next image of the bin
when the first is blurred or fails to download. Every listed image ends up in ``images_qc`` with a reason.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import LineString

from raasta.core import geo
from raasta.core.config import Config
from raasta.core.contracts import columns

log = logging.getLogger(__name__)

QC_SIDE_PX = (
    1024  # pixel checks run on a copy this wide, so the threshold does not depend on image size
)


def select_candidates(
    listing: pd.DataFrame, line: LineString, crs: Any, cfg: Config
) -> pd.DataFrame:
    """The listing with ``chainage_m, offset_m, heading_delta_deg, direction, bin_id, rank, reason``.

    ``reason`` is set for images that cannot be used (``rank`` is then -1); usable images get the rank of their
    preference inside their bin (0 = best).
    """
    q = cfg.pipeline.qc
    df = listing.reset_index(drop=True).copy()
    df["reason"] = None
    df.loc[df["camera_type"].isin(q.reject_camera_types), "reason"] = "camera_type"
    df.loc[df["reason"].isna() & (df["lon"].isna() | df["lat"].isna()), "reason"] = "no_position"
    df.loc[df["reason"].isna() & df["heading_deg"].isna(), "reason"] = "no_heading"
    years = pd.to_datetime(df["captured_at"], utc=True).dt.year
    df.loc[df["reason"].isna() & (years < q.min_capture_year), "reason"] = "too_old"
    df["chainage_m"] = np.nan
    df["offset_m"] = np.nan
    df["heading_delta_deg"] = np.nan
    ok = df["reason"].isna()
    if ok.any():
        x, y = geo.lonlat_to_xy(
            crs, df.loc[ok, "lon"].to_numpy(float), df.loc[ok, "lat"].to_numpy(float)
        )
        ch, off, _ = geo.locate_many(line, x, y)
        bearing = geo.bearings_deg(line, ch)
        delta = np.abs(
            (df.loc[ok, "heading_deg"].to_numpy(float) - bearing + 180.0) % 360.0 - 180.0
        )
        df.loc[ok, "chainage_m"], df.loc[ok, "offset_m"], df.loc[ok, "heading_delta_deg"] = (
            ch,
            off,
            delta,
        )
        at_end = (
            ok
            & ((df["chainage_m"] <= 1e-6) | (df["chainage_m"] >= line.length - 1e-6))
            & (df["offset_m"] > 1.0)
        )
        df.loc[at_end, "reason"] = (
            "beyond_corridor_end"  # projects onto an end point: not alongside the road
        )
        ok = df["reason"].isna()
        df.loc[ok & (df["offset_m"] > q.max_snap_distance_m), "reason"] = "too_far_from_road"
        ok = df["reason"].isna()
        sideways = (df["heading_delta_deg"] > q.max_heading_delta_deg) & (
            df["heading_delta_deg"] < 180.0 - q.max_heading_delta_deg
        )
        df.loc[ok & sideways, "reason"] = "heading_off_road"
    df["direction"] = np.where(df["heading_delta_deg"] < 90.0, "forward", "backward")
    df["bin_id"] = np.floor(df["chainage_m"] / cfg.pipeline.frame_bin_m).astype("Int64")
    df["rank"] = -1
    usable = df["reason"].isna()
    if usable.any():
        u = df[usable].assign(
            _t=pd.to_datetime(df.loc[usable, "captured_at"], utc=True),
            _q=df.loc[usable, "quality_score"].astype(float).fillna(-1.0),
        )
        u = u.sort_values(
            ["direction", "bin_id", "_t", "_q", "heading_delta_deg", "image_id"],
            ascending=[True, True, False, False, True, True],
        )
        df.loc[u.index, "rank"] = u.groupby(["direction", "bin_id"]).cumcount().to_numpy()
    return df


def pixel_stats(path: Path) -> tuple[float, float, int, int]:
    """``(laplacian variance, mean luminance, width, height)`` of an image (checks on a 1024 px wide copy)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"cannot read image {path}")
    h, w = img.shape
    small = (
        cv2.resize(img, (QC_SIDE_PX, round(h * QC_SIDE_PX / w)), interpolation=cv2.INTER_AREA)
        if w > QC_SIDE_PX
        else img
    )
    return float(cv2.Laplacian(small, cv2.CV_64F).var()), float(small.mean()), int(w), int(h)


def is_night(captured_at: pd.Timestamp, luminance: float, cfg: Config) -> bool:
    q = cfg.pipeline.qc
    local = captured_at.tz_convert("UTC") + pd.Timedelta(hours=q.utc_offset_hours)
    hour = local.hour + local.minute / 60.0
    return bool(
        luminance < q.night_luminance_max.value
        or not (q.day_hours_local[0] <= hour < q.day_hours_local[1])
    )


def choose_frames(
    cands: pd.DataFrame,
    download: Callable[[list[str]], dict[str, Path]],
    cfg: Config,
    stats: Callable[[Path], tuple[float, float, int, int]] = pixel_stats,
) -> tuple[pd.DataFrame, dict[str, tuple[Path, float, float, int, int]]]:
    """Pick one image per bin; returns the candidates with final reasons and, for kept images, their files."""
    q = cfg.pipeline.qc
    df = cands.copy()
    kept: dict[str, tuple[Path, float, float, int, int]] = {}
    stats_of: dict[str, tuple[float, float, int, int]] = {}
    open_bins = set(
        map(tuple, df.loc[df["rank"] >= 0, ["direction", "bin_id"]].astype(str).to_numpy())
    )
    for r in range(q.max_tries_per_bin):
        wave = df[
            (df["rank"] == r)
            & df[["direction", "bin_id"]].astype(str).apply(tuple, axis=1).isin(open_bins)
        ]
        if wave.empty:
            break
        files = download(wave["image_id"].tolist())
        for idx, row in wave.iterrows():
            key = (str(row["direction"]), str(row["bin_id"]))
            path = files.get(row["image_id"])
            if path is None:
                df.at[idx, "reason"] = "download_failed"
                continue
            try:
                blur, lum, w, h = stats(path)
            except OSError:
                df.at[idx, "reason"] = "unreadable"
                continue
            stats_of[row["image_id"]] = (blur, lum, w, h)
            if blur < q.min_blur_laplacian_var:
                df.at[idx, "reason"] = "blurred"
                continue
            kept[row["image_id"]] = (path, blur, lum, w, h)
            open_bins.discard(key)
        log.info("frame selection pass %d: %d bins still open", r + 1, len(open_bins))
    rest = df["reason"].isna() & ~df["image_id"].isin(kept)
    df.loc[rest & (df["rank"] >= q.max_tries_per_bin), "reason"] = "not_tried"
    df.loc[df["reason"].isna() & ~df["image_id"].isin(kept), "reason"] = "bin_duplicate"
    df["blur_var"] = df["image_id"].map(lambda i: stats_of.get(i, (np.nan,))[0])
    df["luminance"] = df["image_id"].map(lambda i: stats_of.get(i, (np.nan, np.nan))[1])
    return df, kept


def intrinsics(
    camera_parameters: Any, width: int, height: int
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """``(fx, fy, cx, cy, k1, k2)`` in pixels from Mapillary ``camera_parameters`` ``[focal, k1, k2]``.

    Mapillary (OpenSfM) normalises the focal length by the larger image side. Without parameters the
    pixel values stay ``None`` and S04 falls back to the default field of view.
    """
    params = list(camera_parameters) if camera_parameters is not None else []
    if len(params) < 1 or not params[0] or float(params[0]) <= 0:
        return None, None, None, None, None, None
    f = float(params[0]) * max(width, height)
    k1 = float(params[1]) if len(params) > 1 else None
    k2 = float(params[2]) if len(params) > 2 else None
    return f, f, width / 2.0, height / 2.0, k1, k2


def build_tables(
    df: pd.DataFrame,
    kept: dict[str, tuple[Path, float, float, int, int]],
    sha: Callable[[str], str],
    cfg: Config,
    source: str = "mapillary",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``images`` (every image that could be placed on the road) and ``images_qc`` (with keep and reason)."""
    placed = df[df["chainage_m"].notna()].reset_index(drop=True)
    img_rows, qc_rows = [], []
    for r in placed.itertuples(index=False):
        k = kept.get(r.image_id)
        w, h = (k[3], k[4]) if k else (int(r.width), int(r.height))
        fx, fy, cx, cy, k1, k2 = intrinsics(r.camera_parameters, w, h)
        captured = pd.Timestamp(r.captured_at)
        img_rows.append({
            "image_id": r.image_id, "source": source, "sequence_id": r.sequence_id or "", "captured_at": captured,
            "lon": float(r.lon), "lat": float(r.lat), "heading_deg": float(r.heading_deg),
            "position_is_computed": bool(r.position_is_computed), "camera_type": r.camera_type or "",
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "k1": k1, "k2": k2, "width": w, "height": h,
            "make": r.make, "model": r.model, "quality_score": None if pd.isna(r.quality_score) else float(r.quality_score),
            "local_path": str(k[0]) if k else "", "sha256": sha(r.image_id) if k else "",
        })  # fmt: skip
        qc_rows.append({
            "image_id": r.image_id, "keep": k is not None, "reason": None if k else r.reason,
            "blur_var": None if pd.isna(r.blur_var) else float(r.blur_var), "chainage_m": float(r.chainage_m),
            "offset_m": float(r.offset_m), "heading_delta_deg": float(r.heading_delta_deg),
            "bin_id": None if pd.isna(r.bin_id) else int(r.bin_id),
            "is_night": bool(is_night(captured, float(r.luminance), cfg)) if k else False,
        })  # fmt: skip
    images = pd.DataFrame(img_rows, columns=[c.name for c in columns("images")])
    qc = pd.DataFrame(qc_rows, columns=[c.name for c in columns("images_qc")])
    return images, qc
