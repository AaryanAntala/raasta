"""Dashcam video plus GPS track to the corridor's image listing (ADR-018).

The pipeline's unit is a geo-tagged frame. A video becomes frames like this:

1. ``read_track``: the GPS track from a GPX file (``trkpt`` with ``time``) or a CSV (``time, lat, lon``).
2. ``video_info``: frame rate, frame count, size and, when the container records it, the recording start time.
3. ``plan_frames``: every frame's time is mapped onto the track (video start plus offset; linear interpolation
   between fixes), and one frame is taken every ``step_m`` metres travelled while the car moves faster than
   ``min_speed_ms``. The heading is the track bearing around the frame. Frames before the first or after the
   last GPS fix are never used.
4. ``extract_frames``: one sequential pass over the video writes the planned frames as JPEG.
5. ``listing``: a table in the Mapillary listing's columns, so stage S01 applies the same map-matching, 5 m
   binning, sharpness and night checks to video frames as to Mapillary images.

What a video cannot give and the run says so: lens intrinsics come from the stated horizontal field of view
(no distortion model), and the camera's horizon row is estimated from the frames (``camera.horizon_row``),
which reads 20-50 px low on NH-48, so distances on the ground are less certain than on a measured corridor.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EARTH_R = 6_371_008.8
LISTING_COLUMNS = [
    "image_id", "lon", "lat", "position_is_computed", "heading_deg", "captured_at", "camera_type",
    "camera_parameters", "sequence_id", "width", "height", "make", "model", "quality_score", "thumb_url",
]  # fmt: skip


class VideoError(ValueError):
    """The video or the track cannot be used (no timestamps, no overlap, unreadable file)."""


@dataclass(frozen=True)
class Fix:
    t: float  # seconds since the epoch, UTC
    lat: float
    lon: float


# ---- track ----------------------------------------------------------------------------------------------
def _parse_time(s: str) -> float:
    s = s.strip()
    try:
        return float(s)  # epoch seconds
    except ValueError:
        pass
    ts = pd.Timestamp(s)
    if ts.tzinfo is None:
        ts = ts.tz_localize(
            "UTC"
        )  # GPX times are UTC by definition; CSV without a zone is taken as UTC
    return float(ts.timestamp())


def read_track(path: Path) -> list[Fix]:
    """GPS fixes in time order. GPX: ``trkpt`` (or ``rtept``) elements with a ``time`` child. CSV: a header
    with ``time`` (ISO 8601 or epoch seconds), ``lat`` and ``lon`` (``latitude``/``longitude`` also accepted)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    fixes: list[Fix] = []
    if path.suffix.lower() == ".gpx" or text.lstrip().startswith("<"):
        root = ET.fromstring(text)
        for el in root.iter():
            if el.tag.rsplit("}", 1)[-1] not in ("trkpt", "rtept"):
                continue
            t = next((c.text for c in el if c.tag.rsplit("}", 1)[-1] == "time" and c.text), None)
            if t is None:
                continue
            fixes.append(Fix(_parse_time(t), float(el.attrib["lat"]), float(el.attrib["lon"])))
    else:
        rows = list(csv.DictReader(text.splitlines()))
        if not rows:
            raise VideoError(f"{path.name}: no rows")
        keys = {k.strip().lower(): k for k in rows[0]}
        tk = keys.get("time") or keys.get("timestamp")
        la = keys.get("lat") or keys.get("latitude")
        lo = keys.get("lon") or keys.get("lng") or keys.get("longitude")
        if not (tk and la and lo):
            raise VideoError(f"{path.name}: the CSV needs columns time, lat and lon")
        for r in rows:
            if r[la] and r[lo] and r[tk]:
                fixes.append(Fix(_parse_time(r[tk]), float(r[la]), float(r[lo])))
    if len(fixes) < 2:
        raise VideoError(
            f"{path.name}: fewer than two timed GPS fixes (a track without times cannot be synchronised)"
        )
    fixes.sort(key=lambda f: f.t)
    dedup = [fixes[0]]
    for f in fixes[1:]:
        if f.t > dedup[-1].t:
            dedup.append(f)
    for f in dedup:
        if not (-90 <= f.lat <= 90 and -180 <= f.lon <= 180):
            raise VideoError(f"{path.name}: coordinate out of range ({f.lat}, {f.lon})")
    return dedup


def haversine_m(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return np.asarray(2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def bearing_deg(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.asarray((np.degrees(np.arctan2(y, x)) + 360.0) % 360.0)


# ---- video ----------------------------------------------------------------------------------------------
def _creation_time(path: Path) -> datetime | None:
    """The container's ``creation_time`` via ffprobe, when ffprobe is installed and the tag exists."""
    if shutil.which("ffprobe") is None:
        return None
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout  # fmt: skip
        tag = json.loads(out).get("format", {}).get("tags", {}).get("creation_time")
        return pd.Timestamp(tag).tz_convert("UTC").to_pydatetime() if tag else None
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def video_info(path: Path) -> dict[str, Any]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"{path.name}: cannot open the video (unsupported codec or not a video)")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or n <= 0 or w <= 0 or h <= 0:
        raise VideoError(f"{path.name}: the video reports no frame rate, frame count or size")
    created = _creation_time(path)
    return {
        "fps": fps,
        "n_frames": n,
        "width": w,
        "height": h,
        "duration_s": n / fps,
        "creation_time": created,
    }


def plan_frames(
    track: list[Fix],
    fps: float,
    n_frames: int,
    start_t: float,
    *,
    step_m: float = 2.5,
    min_speed_ms: float = 2.0,
) -> pd.DataFrame:
    """Frames to extract: ``frame, t, lat, lon, heading_deg, dist_m, speed_ms`` (one per ``step_m`` travelled).

    ``start_t`` is the UTC time (epoch seconds) of the video's first frame."""
    tt = np.array([f.t for f in track])
    la = np.array([f.lat for f in track])
    lo = np.array([f.lon for f in track])
    ft = start_t + np.arange(n_frames) / fps
    inside = (ft >= tt[0]) & (ft <= tt[-1])
    if not inside.any():
        raise VideoError(
            "the video and the GPS track do not overlap in time: check the recording clock or give an offset"
        )
    idx = np.flatnonzero(inside)
    t = ft[idx]
    lat, lon = np.interp(t, tt, la), np.interp(t, tt, lo)
    seg = np.concatenate([[0.0], haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])])
    dist = np.cumsum(seg)
    # speed over about one second either side, so GPS jitter at standstill does not count as travel
    k = max(1, round(fps))
    a, b = (
        np.clip(np.arange(len(t)) - k, 0, len(t) - 1),
        np.clip(np.arange(len(t)) + k, 0, len(t) - 1),
    )
    span = np.maximum(t[b] - t[a], 1e-6)
    speed = haversine_m(lat[a], lon[a], lat[b], lon[b]) / span
    heading = bearing_deg(lat[a], lon[a], lat[b], lon[b])
    keep: list[int] = []
    next_d = 0.0
    for j in range(len(t)):
        if speed[j] < min_speed_ms:
            continue
        if dist[j] >= next_d:
            keep.append(j)
            next_d = dist[j] + step_m
    if not keep:
        raise VideoError(
            "the car never moves faster than the minimum speed while the GPS track covers the video"
        )
    sel = np.array(keep)
    return pd.DataFrame({
        "frame": idx[sel], "t": t[sel], "lat": lat[sel], "lon": lon[sel], "heading_deg": heading[sel],
        "dist_m": dist[sel], "speed_ms": speed[sel],
    })  # fmt: skip


def extract_frames(
    video: Path, plan: pd.DataFrame, ids: list[str], out_dir: Path,
    progress: Callable[[float], None] | None = None, jpeg_quality: int = 92,
) -> dict[str, Path]:  # fmt: skip
    """Write the planned frames (one sequential pass; seeking is unreliable in many codecs)."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = dict(zip(plan["frame"].astype(int), ids, strict=True))
    last = max(wanted)
    cap = cv2.VideoCapture(str(video))
    out: dict[str, Path] = {}
    i = 0
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in wanted:
            ok, img = cap.retrieve()
            if ok and img is not None:
                p = out_dir / f"{wanted[i]}.jpg"
                cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                out[wanted[i]] = p
            if progress and len(out) % 25 == 0:
                progress(len(out) / len(wanted))
        i += 1
    cap.release()
    return out


def focal_normalised(hfov_deg: float, width: int, height: int) -> float:
    """Focal length divided by the larger image side (the OpenSfM convention ``ingest.intrinsics`` reads)."""
    f_px = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return f_px / max(width, height)


def listing(
    plan: pd.DataFrame, ids: list[str], info: dict[str, Any], sequence_id: str, hfov_deg: float,
    make: str = "", model: str = "",
) -> pd.DataFrame:  # fmt: skip
    """The frames as an image listing (Mapillary listing columns)."""
    f = focal_normalised(hfov_deg, info["width"], info["height"])
    return pd.DataFrame({
        "image_id": ids, "lon": plan["lon"].to_numpy(), "lat": plan["lat"].to_numpy(),
        "position_is_computed": False, "heading_deg": plan["heading_deg"].to_numpy(),
        "captured_at": [datetime.fromtimestamp(float(t), UTC) for t in plan["t"]],
        "camera_type": "perspective", "camera_parameters": [[f, 0.0, 0.0]] * len(ids),
        "sequence_id": sequence_id, "width": info["width"], "height": info["height"],
        "make": make or None, "model": model or None, "quality_score": None, "thumb_url": None,
    })[LISTING_COLUMNS]  # fmt: skip


def video_dir(data_dir: Path, corridor_id: str) -> Path:
    return data_dir / "raw" / "video" / corridor_id


def ingest_video(
    video: Path,
    track_file: Path,
    corridor_id: str,
    data_dir: Path,
    *,
    hfov_deg: float,
    offset_s: float = 0.0,
    step_m: float = 2.5,
    min_speed_ms: float = 2.0,
    progress: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Frames, ``listing.parquet`` and ``ingest_manifest.json`` under ``data/raw/video/<corridor>/``."""
    tell = progress or (lambda step, frac: None)
    track = read_track(track_file)
    info = video_info(video)
    created = info["creation_time"]
    start = (created.timestamp() if created else track[0].t) + offset_s
    plan = plan_frames(
        track, info["fps"], info["n_frames"], start, step_m=step_m, min_speed_ms=min_speed_ms
    )
    digest = hashlib.sha256(
        f"{video.name}:{video.stat().st_size}:{corridor_id}".encode()
    ).hexdigest()[:10]
    ids = [f"v{digest}_{int(fr):07d}" for fr in plan["frame"]]
    out = video_dir(data_dir, corridor_id)
    frames = extract_frames(video, plan, ids, out / "frames", progress=lambda x: tell("frames", x))
    tell("frames", 1.0)
    keep = [i for i in ids if i in frames]
    plan = plan[[i in frames for i in ids]].reset_index(drop=True)
    lst = listing(plan, keep, info, f"video_{digest}", hfov_deg)
    lst.to_parquet(out / "listing.parquet")
    manifest = {
        "corridor": corridor_id, "video": video.name, "track": track_file.name,
        "video_seconds": round(info["duration_s"], 1), "fps": info["fps"], "frame_size": [info["width"], info["height"]],
        "clock": "container creation_time" if created else "track start (no creation time in the video)",
        "offset_s": offset_s, "step_m": step_m, "min_speed_ms": min_speed_ms, "hfov_deg": hfov_deg,
        "n_fixes": len(track), "n_frames": len(keep), "track_km": round(float(plan["dist_m"].iloc[-1]) / 1000, 2) if len(plan) else 0,
        "start_lonlat": [float(plan["lon"].iloc[0]), float(plan["lat"].iloc[0])],
        "end_lonlat": [float(plan["lon"].iloc[-1]), float(plan["lat"].iloc[-1])],
        "captured_from": datetime.fromtimestamp(float(plan["t"].iloc[0]), UTC).isoformat(),
    }  # fmt: skip
    (out / "ingest_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def read_frame_index(path: Path) -> list[tuple[Path, float]]:
    """``(image file, UTC time)`` per row of a CSV with columns ``file`` (relative to the CSV) and ``time``
    (ISO 8601 or epoch seconds): a photo survey, or the keyframes of a dashcam dataset."""
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    if not rows or not {"file", "time"} <= {k.strip().lower() for k in rows[0]}:
        raise VideoError(f"{path.name}: the frame index needs columns file and time")
    out = []
    for r in rows:
        r = {k.strip().lower(): v for k, v in r.items()}
        f = (path.parent / r["file"]).resolve()
        if not f.is_file():
            raise VideoError(f"{path.name}: {r['file']} does not exist")
        out.append((f, _parse_time(r["time"])))
    return sorted(out, key=lambda x: x[1])


def ingest_frames(
    index: Path,
    track_file: Path,
    corridor_id: str,
    data_dir: Path,
    *,
    hfov_deg: float,
    offset_s: float = 0.0,
    min_speed_ms: float = 2.0,
    progress: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Like ``ingest_video`` for frames that already exist as images (no decoding, no re-encoding): each frame
    is placed on the track at its own time plus ``offset_s``. Files are copied byte for byte, so their hashes
    match the source (a GPU job can fetch the same bytes elsewhere). Image ids are the file stems."""
    import cv2

    tell = progress or (lambda step, frac: None)
    track = read_track(track_file)
    frames = read_frame_index(index)
    tt = np.array([f.t for f in track])
    la, lo = np.array([f.lat for f in track]), np.array([f.lon for f in track])
    times = np.array([t + offset_s for _, t in frames])
    inside = (times >= tt[0]) & (times <= tt[-1])
    if not inside.any():
        raise VideoError(
            "the frames and the GPS track do not overlap in time: check the clocks or give an offset"
        )
    t = times[inside]
    lat, lon = np.interp(t, tt, la), np.interp(t, tt, lo)
    a_lat, a_lon = np.interp(t - 1.0, tt, la), np.interp(t - 1.0, tt, lo)  # one second either side
    b_lat, b_lon = np.interp(t + 1.0, tt, la), np.interp(t + 1.0, tt, lo)
    speed = haversine_m(a_lat, a_lon, b_lat, b_lon) / 2.0
    heading = bearing_deg(a_lat, a_lon, b_lat, b_lon)
    moving = speed >= min_speed_ms
    files = [f for (f, _), ok in zip(frames, inside, strict=True) if ok]
    out = video_dir(data_dir, corridor_id)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    for k, f in enumerate(files):
        if not moving[k]:
            ids.append("")
            continue
        image_id = re.sub(r"[^A-Za-z0-9_-]", "_", f.stem)
        shutil.copyfile(f, out / "frames" / f"{image_id}.jpg")
        ids.append(image_id)
        if k % 100 == 0:
            tell("frames", k / len(files))
    tell("frames", 1.0)
    keep = np.array([bool(i) for i in ids])
    if not keep.any():
        raise VideoError(
            "the car never moves faster than the minimum speed while the GPS track covers the frames"
        )
    first = cv2.imread(str(files[int(np.flatnonzero(keep)[0])]))
    if first is None:
        raise VideoError(f"cannot read {files[int(np.flatnonzero(keep)[0])]}")
    h, w = first.shape[:2]
    plan = pd.DataFrame(
        {"t": t[keep], "lat": lat[keep], "lon": lon[keep], "heading_deg": heading[keep]}
    )
    kept_ids = [i for i in ids if i]
    seq = hashlib.sha256(f"{index.name}:{corridor_id}".encode()).hexdigest()[:10]
    lst = listing(plan, kept_ids, {"width": w, "height": h}, f"frames_{seq}", hfov_deg)
    lst.to_parquet(out / "listing.parquet")
    seg = haversine_m(lat[keep][:-1], lon[keep][:-1], lat[keep][1:], lon[keep][1:])
    manifest = {
        "corridor": corridor_id, "frames": index.name, "track": track_file.name, "frame_size": [w, h],
        "clock": "frame times from the index", "offset_s": offset_s, "min_speed_ms": min_speed_ms, "hfov_deg": hfov_deg,
        "n_fixes": len(track), "n_frames": len(kept_ids), "track_km": round(float(seg.sum()) / 1000, 2),
        "start_lonlat": [float(plan["lon"].iloc[0]), float(plan["lat"].iloc[0])],
        "end_lonlat": [float(plan["lon"].iloc[-1]), float(plan["lat"].iloc[-1])],
        "captured_from": datetime.fromtimestamp(float(plan["t"].iloc[0]), UTC).isoformat(),
    }  # fmt: skip
    (out / "ingest_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
