"""A new corridor from an uploaded dashcam video, run end to end on this machine (ADR-018).

``create_video_corridor``: frames from the video (``video.ingest_video``), the road from OpenStreetMap
(the ref the user gives, or ``osm.infer_road``), the camera horizon estimated from the frames, and a corridor file
under ``<data dir>/corridors/``. ``process_video_corridor``: stages up to S01, then the GPU job's work on the CPU
(``batch_job.process_frames`` with the ONNX exports), then every remaining stage.

Privacy: video frames carry no blur at all (unlike Mapillary's), and EgoBlur is not available yet, so every person
and every vehicle class of the vehicle mask that the COCO detector finds is blurred whole, at a recall-biased
threshold, before any frame is stored for serving. Engine name in the blur log: ``coco_person_vehicle``.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from raasta.core.artefacts import read_artefact
from raasta.core.config import load_config
from raasta.core.run import RunManager
from raasta.video import read_track, video_dir

PRIVACY_CONF = 0.2  # recall first: a missed face costs more than a blurred tree
PRIVACY_ENGINE = "coco_person_vehicle"
Progress = Callable[[str, float], None]


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return (s or "corridor")[:48]


def estimate_camera(
    frames: list[Path], width: int, height: int, bonnet_frac: float
) -> dict[str, Any]:
    """Horizon row from the frames (``camera.horizon_row``; centre row when it cannot tell) and a flat bonnet line."""
    from raasta.camera import horizon_row

    h, _ = horizon_row([str(p) for p in frames])
    row = float(h) if h is not None else height / 2.0
    cam: dict[str, Any] = {
        "frame_size": [width, height],
        "horizon_row": round(row, 1),
        "horizon_sd_px": 40.0,
        "bonnet": [[0.0, height * (1 - bonnet_frac)], [float(width), height * (1 - bonnet_frac)]] if bonnet_frac > 0 else [],
        "source": ("horizon estimated from the video frames (camera.py; reads 20-50 px low on NH-48)" if h is not None
                   else "horizon not found in the frames: image centre assumed") + "; bonnet as stated at upload",
    }  # fmt: skip
    return cam


def looks_like_night(frames: list[Path], captured_from: str, cfg: Any) -> bool:
    """Whether the drive was made in the dark: the median brightness of up to 40 frames, and the clock time of the
    first frame, judged by the same rule as the frame checks (``ingest.is_night``)."""
    import cv2
    import numpy as np
    import pandas as pd

    from raasta.ingest import is_night

    pick = frames[:: max(1, len(frames) // 40)][:40]
    lum = []
    for f in pick:
        im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            lum.append(float(im.mean()))
    if not lum:
        return False
    when = pd.Timestamp(captured_from)
    when = when.tz_localize("UTC") if when.tzinfo is None else when
    return is_night(when, float(np.median(lum)), cfg)


def create_video_corridor(
    data_dir: Path,
    video: Path | None,
    track: Path,
    *,
    name: str,
    frames_index: Path | None = None,
    imagery_credit: str | None = None,
    corridor_id: str | None = None,
    road_ref: str | None = None,
    hfov_deg: float = 90.0,
    offset_s: float = 0.0,
    bonnet_frac: float = 0.0,
    config_dir: Path | None = None,
    progress: Progress | None = None,
) -> str:
    """Ingest the video (or the frames listed in ``frames_index``) and write ``<data dir>/corridors/<id>.yaml``;
    returns the corridor id."""
    from raasta.sources.osm import infer_road
    from raasta.video import ingest_frames, ingest_video

    if (video is None) == (frames_index is None):
        raise ValueError("give either a video or a frame index, not both")

    tell = progress or (lambda step, frac: None)
    cfg = load_config(config_dir, data_dir / "corridors")
    cid = corridor_id or slug(name)
    if cid in cfg.corridors and not (data_dir / "corridors" / f"{cid}.yaml").exists():
        raise ValueError(f"corridor id {cid} is already used by a configured corridor")
    tell("frames", 0.0)
    fixes = read_track(track)
    pts = [(f.lon, f.lat) for f in fixes]
    # the road comes from the GPS track alone, so the OpenStreetMap lookup (a network wait) runs while frames are cut
    with ThreadPoolExecutor(1) as pool:
        road = pool.submit(infer_road, pts, cfg, data_dir / "cache" / "osm", ref=road_ref or None)
        if video is not None:
            m = ingest_video(video, track, cid, data_dir, hfov_deg=hfov_deg, offset_s=offset_s,
                             progress=lambda step, f: tell("frames", f))  # fmt: skip
        else:
            assert frames_index is not None
            m = ingest_frames(frames_index, track, cid, data_dir, hfov_deg=hfov_deg, offset_s=offset_s,
                              progress=lambda step, f: tell("frames", f))  # fmt: skip
        tell("road", 0.0)
        osm, hclass = road.result()
    start, end = osm.start_lonlat, osm.end_lonlat
    assert start is not None and end is not None  # infer_road always sets both
    frames = sorted((video_dir(data_dir, cid) / "frames").glob("*.jpg"))
    w, h = m["frame_size"]
    corridor = {
        "id": cid, "name": name, "imagery": "video_gpx", "road_category": "highway", "highway_class": hclass,
        "direction": "forward", "buffer_m": 30,
        "osm": {"ref": osm.ref, "start_lonlat": list(start), "end_lonlat": list(end)},
        "as_of_date": m["captured_from"][:10],
        "camera": estimate_camera(frames, w, h, bonnet_frac),
        "min_views_distress": 1,
        **({"imagery_credit": imagery_credit} if imagery_credit else {}),
        **({"lighting": "night"} if looks_like_night(frames, m["captured_from"], cfg) else {}),
    }  # fmt: skip
    out = data_dir / "corridors" / f"{cid}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Created from {m.get('video') or m.get('frames')} ({m['track_km']} km, {m['n_frames']} frames). "
              "Camera geometry is estimated, not measured.\n")  # fmt: skip
    out.write_text(header + yaml.safe_dump(corridor, sort_keys=False), encoding="utf-8")
    load_config(
        config_dir, data_dir / "corridors"
    )  # fail now, not in the pipeline, if the file is invalid
    tell("road", 1.0)
    return cid


def process_video_corridor(
    data_dir: Path,
    corridor_id: str,
    *,
    config_dir: Path | None = None,
    progress: Progress | None = None,
    stop_after_ingest: bool = False,
) -> str:
    """Run the whole pipeline for a video corridor on this machine; returns the run id. ``stop_after_ingest``:
    stop once the frames are placed and checked (S01), so detection can run on a GPU (``raasta gpu bundle``)."""
    from raasta.models.batch_job import process_frames
    from raasta.models.registry import skippable_supplements
    from raasta.stages import build_registry

    tell = progress or (lambda step, frac: None)
    cfg = load_config(config_dir, data_dir / "corridors")
    if cfg.corridors[corridor_id].imagery != "video_gpx":
        raise ValueError(f"{corridor_id} is not a video corridor")
    registry = build_registry()
    tell("ingest", 0.0)
    manager = RunManager(data_dir, registry, cfg, corridor_id)
    manager.execute(until_stage="S01")
    run_dir = manager.run_dir
    images = read_artefact("images", run_dir / "S01_ingest")
    qc = read_artefact("images_qc", run_dir / "S01_ingest")
    kept = images[images["image_id"].isin(qc.loc[qc["keep"], "image_id"])]
    files = {
        str(i): Path(str(p)) for i, p in zip(kept["image_id"], kept["local_path"], strict=True)
    }
    tell("ingest", 1.0)
    if stop_after_ingest:
        return run_dir.name
    work = data_dir / "cache" / "local_job" / corridor_id
    shutil.rmtree(work, ignore_errors=True)
    weights = data_dir / "weights"
    has_c = bool(cfg.models.registry["C"].onnx_weights)
    manifest = process_frames(
        files, cfg, weights, work,
        bundle_manifest={"run": run_dir.name, "corridor": corridor_id, "band": None, "weights": {}},
        privacy_from_coco=PRIVACY_CONF, privacy_engine=PRIVACY_ENGINE, classify=has_c, onnx=True,
        progress=tell, skip_roles=skippable_supplements(cfg, "video_gpx"),
    )  # fmt: skip
    gpu = data_dir / "gpu" / corridor_id
    gpu.mkdir(parents=True, exist_ok=True)
    for f in (
        "detections_raw.parquet",
        "privacy_boxes.parquet",
        "crop_labels_raw.parquet",
        "vehicles_raw.parquet",
        "job_manifest.json",
    ):
        if (work / f).exists():
            shutil.copy2(work / f, gpu / f)
        elif (gpu / f).exists():
            (gpu / f).unlink()
    shutil.rmtree(work, ignore_errors=True)  # unblurred working copies never outlive the job
    tell("analysis", 0.0)
    manager.execute()
    tell("analysis", 1.0)
    (run_dir / "_local_job.json").write_text(
        json.dumps({k: manifest[k] for k in ("detectors", "backend", "seconds")}, indent=2)
    )
    return run_dir.name
