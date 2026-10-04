"""The GPU part of the pipeline (PLAN §7; tasks B5, C8): runs on Kaggle or any GPU box.

A bundle (``gpu_bundle.py``) holds the list of selected frames with their download links and hashes, and the
weights of Models A and B laid out as in ``data/weights``. ``run_job`` downloads the frames, checks every hash,
blurs faces and licence plates when a blur model is available (EgoBlur Gen2, task B5), runs the detectors on
the blurred pixels at a low score floor, and writes three small files: ``detections_raw.parquet`` (every box
above the floor, so operating thresholds can be chosen later without a GPU), ``privacy_boxes.parquet`` and
``job_manifest.json``. Images never leave the GPU box; the laptop re-applies the privacy boxes itself.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from raasta.core.config import Config
from raasta.models.base import Detection
from raasta.models.crops import square_crop
from raasta.models.onnx_backend import nms
from raasta.models.registry import load_classifier, load_detector

RAW_FLOOR = 0.05  # boxes below this score are never useful
DET_COLUMNS = [
    "raw_id", "image_id", "model", "mode", "imgsz", "class_id", "class_name", "score",
    "x1", "y1", "x2", "y2", "model_version",
]  # fmt: skip
CROP_COLUMNS = ["raw_id", "image_id", "classifier", "label", "score", "model_version"]
TILE_PX, TILE_OVERLAP_PX, TILE_NMS_IOU = 640, 160, 0.5
PRIVACY_COLUMNS = ["image_id", "kind", "score", "x1", "y1", "x2", "y2"]


def download_frames(
    frames: pd.DataFrame, out_dir: Path, get: Callable[[str], bytes], workers: int = 16
) -> dict[str, Path]:
    """Download every frame and keep those whose sha256 matches the one recorded at ingest."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(row: Any) -> tuple[str, Path | None]:
        path = out_dir / f"{row.image_id}.jpg"
        try:
            body = path.read_bytes() if path.exists() else get(row.url)
        except Exception:
            return row.image_id, None
        if hashlib.sha256(body).hexdigest() != row.sha256:
            return row.image_id, None
        path.write_bytes(body)
        return row.image_id, path

    with ThreadPoolExecutor(workers) as pool:
        return {i: p for i, p in pool.map(one, frames.itertuples(index=False)) if p is not None}


def blur_boxes(img: Any, boxes: list[tuple[float, float, float, float]]) -> Any:
    """Gaussian-blur each box in place (the same operation the laptop applies for the served copies)."""
    import cv2

    h, w = img.shape[:2]
    for x1, y1, x2, y2 in boxes:
        a, b = max(0, int(x1)), max(0, int(y1))
        c, d = min(w, int(x2) + 1), min(h, int(y2) + 1)
        if c <= a or d <= b:  # empty after clipping; even a tiny face box is blurred
            continue
        k = max(3, (max(c - a, d - b) // 2) | 1)
        img[b:d, a:c] = cv2.GaussianBlur(img[b:d, a:c], (k, k), 0)
    return img


def band_tiles(
    width: int,
    height: int,
    top: int,
    bottom: int,
    tile: int = TILE_PX,
    overlap: int = TILE_OVERLAP_PX,
) -> list[tuple[int, int, int, int]]:
    """Tiles ``(x0, y0, x1, y1)`` covering rows ``top..bottom`` at native resolution, overlapping by ``overlap``."""
    top, bottom = max(0, top), min(height, bottom)
    if bottom <= top:
        return []

    def starts(length: int) -> list[int]:
        if length <= tile:
            return [0]
        out = list(range(0, length - tile + 1, tile - overlap))
        return out if out[-1] == length - tile else [*out, length - tile]

    return [
        (x, top + y, min(width, x + tile), min(bottom, top + y + tile))
        for y in starts(bottom - top)
        for x in starts(width)
    ]


def merge_tile_hits(
    hits: list[tuple[int, float, tuple[float, float, float, float]]], iou: float = TILE_NMS_IOU
) -> list[tuple[int, float, tuple[float, float, float, float]]]:
    """Class-aware NMS over boxes from overlapping tiles (frame coordinates)."""
    if not hits:
        return []
    import numpy as np

    boxes = np.array([b for _, _, b in hits], dtype=float)
    keep = nms(boxes, np.array([s for _, s, _ in hits]), np.array([c for c, _, _ in hits]), iou)
    return [hits[k] for k in keep]


def run_job(
    bundle: Path,
    cfg: Config,
    out_dir: Path,
    *,
    get: Callable[[str], bytes],
    privacy: Callable[[Any], list[tuple[str, float, tuple[float, float, float, float]]]]
    | None = None,
    privacy_engine: str = "mapillary_source_only",
    detector_sizes: dict[str, list[int]] | None = None,
    band_roles: tuple[str, ...] = (),
    classify: bool = False,
) -> dict[str, Any]:
    """``detector_sizes``: full-frame inference sizes per role. ``band_roles``: roles also run on native-resolution
    tiles of the road band (rows from the bundle's camera geometry). ``classify``: Classifier C on every sign box."""
    import cv2

    started = time.time()
    frames = pd.read_parquet(bundle / "frames.parquet")
    bundle_manifest = json.loads((bundle / "bundle_manifest.json").read_text())
    files = download_frames(frames, out_dir / "frames", get)
    sizes = detector_sizes or {
        "A": [cfg.models.registry["A"].imgsz],
        "B": [cfg.models.registry["B"].imgsz],
    }
    detectors = {role: load_detector(role, cfg, bundle / "weights") for role in sizes}
    blurred_dir = out_dir / "blurred"
    blurred_dir.mkdir(parents=True, exist_ok=True)
    priv_rows: list[dict[str, Any]] = []
    paths: list[Path] = []
    for image_id, path in sorted(files.items()):
        img = cv2.imread(str(path))
        if img is None:
            raise OSError(f"cannot read {path}")
        hits = privacy(img) if privacy else []
        for kind, score, (x1, y1, x2, y2) in hits:
            priv_rows.append(
                {
                    "image_id": image_id,
                    "kind": kind,
                    "score": score,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
        if hits:
            img = blur_boxes(img, [b for _, _, b in hits])
        target = blurred_dir / f"{image_id}.jpg"
        cv2.imwrite(str(target), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(target)
    det_rows: list[dict[str, Any]] = []

    def add(d: Any, role: str, mode: str, imgsz: int, version: str) -> None:
        x1, y1, x2, y2 = d.box_xyxy
        det_rows.append({
            "raw_id": f"r{len(det_rows):08d}", "image_id": d.image_id, "model": role, "mode": mode, "imgsz": imgsz,
            "class_id": d.class_id, "class_name": d.class_name, "score": d.score, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "model_version": version,
        })  # fmt: skip

    for role, det in detectors.items():
        for imgsz in sizes[role]:
            det.imgsz = imgsz  # type: ignore[attr-defined]
            floor = dict.fromkeys(det.classes, RAW_FLOOR)
            for batch in (paths[i : i + 256] for i in range(0, len(paths), 256)):
                for dets in det.predict(batch, floor):
                    for d in dets:
                        add(d, role, "full", imgsz, det.version)
    band = bundle_manifest.get("band")
    if band_roles and not band:
        raise ValueError("band inference needs the corridor's camera geometry in the bundle")
    for role in band_roles:
        det = detectors[role]
        det.imgsz = TILE_PX  # type: ignore[attr-defined]
        floor = dict.fromkeys(det.classes, RAW_FLOOR)
        for path in paths:
            frame = cv2.imread(str(path))
            if frame is None:
                raise OSError(f"cannot read {path}")
            h, w = frame.shape[:2]
            sy = h / band["frame_size"][1]
            tiles = band_tiles(w, h, round(band["top"] * sy), round(band["bottom"] * sy))
            arrays = [frame[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles]
            per_tile = det.predict_arrays(arrays, [path.stem] * len(tiles), floor)  # type: ignore[attr-defined]
            tile_hits: list[tuple[int, float, tuple[float, float, float, float]]] = []
            for (x0, y0, _, _), tile_dets in zip(tiles, per_tile, strict=True):
                for hit in tile_dets:
                    bx = hit.box_xyxy
                    tile_hits.append(
                        (hit.class_id, hit.score, (bx[0] + x0, bx[1] + y0, bx[2] + x0, bx[3] + y0))
                    )
            for c, sc, b in merge_tile_hits(tile_hits):
                add(
                    Detection(path.stem, role, c, det.classes[c], sc, b),
                    role,
                    "band",
                    TILE_PX,
                    det.version,
                )
    crop_rows: list[dict[str, Any]] = []
    clf = load_classifier("C", cfg, bundle / "weights") if classify else None
    if clf is not None:
        signs = [r for r in det_rows if r["class_name"] == "traffic_sign"]
        by_image: dict[str, list[dict[str, Any]]] = {}
        for r in signs:
            by_image.setdefault(r["image_id"], []).append(r)
        for image_id, rows in sorted(by_image.items()):
            img = cv2.imread(str(blurred_dir / f"{image_id}.jpg"))
            crops = [square_crop(img, (r["x1"], r["y1"], r["x2"], r["y2"])) for r in rows]
            for r, (label, score) in zip(rows, clf.predict(crops), strict=True):
                crop_rows.append(
                    {
                        "raw_id": r["raw_id"],
                        "image_id": image_id,
                        "classifier": "C",
                        "label": label,
                        "score": score,
                        "model_version": clf.version,
                    }
                )
    pd.DataFrame(det_rows, columns=DET_COLUMNS).to_parquet(out_dir / "detections_raw.parquet")
    pd.DataFrame(priv_rows, columns=PRIVACY_COLUMNS).to_parquet(out_dir / "privacy_boxes.parquet")
    pd.DataFrame(crop_rows, columns=CROP_COLUMNS).to_parquet(out_dir / "crop_labels_raw.parquet")
    manifest = {
        "bundle": bundle_manifest,
        "n_frames": len(frames), "n_downloaded": len(files), "missing": sorted(set(frames["image_id"]) - set(files)),
        "privacy_engine": privacy_engine, "n_privacy_boxes": len(priv_rows),
        "detectors": {r: {"version": d.version, "imgsz": sizes[r], "band": r in band_roles} for r, d in detectors.items()},
        "classifiers": {"C": clf.version} if clf is not None else {},
        "n_crop_labels": len(crop_rows),
        "raw_floor": RAW_FLOOR, "n_detections": len(det_rows), "seconds": round(time.time() - started, 1),
    }  # fmt: skip
    (out_dir / "job_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
