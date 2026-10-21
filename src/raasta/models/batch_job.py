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
from raasta.models.registry import detector_roles, load_classifier, load_detector, load_vehicle_mask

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


VEHICLE_COLUMNS = ["image_id", "class_name", "score", "x1", "y1", "x2", "y2", "model_version"]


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
    privacy_from_coco: float | None = None,
) -> dict[str, Any]:
    """Download the bundle's frames, check their hashes and run ``process_frames`` on them (GPU box)."""
    frames = pd.read_parquet(bundle / "frames.parquet")
    bundle_manifest = json.loads((bundle / "bundle_manifest.json").read_text())
    files = download_frames(frames, out_dir / "frames", get)
    manifest = process_frames(
        files, cfg, bundle / "weights", out_dir, bundle_manifest=bundle_manifest, privacy=privacy,
        privacy_engine=privacy_engine, detector_sizes=detector_sizes, band_roles=band_roles, classify=classify,
        privacy_from_coco=privacy_from_coco,
    )  # fmt: skip
    manifest.update(n_frames=len(frames), missing=sorted(set(frames["image_id"]) - set(files)))
    (out_dir / "job_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def process_frames(
    files: dict[str, Path],
    cfg: Config,
    weights_dir: Path,
    out_dir: Path,
    *,
    bundle_manifest: dict[str, Any],
    privacy: Callable[[Any], list[tuple[str, float, tuple[float, float, float, float]]]]
    | None = None,
    privacy_engine: str = "mapillary_source_only",
    detector_sizes: dict[str, list[int]] | None = None,
    band_roles: tuple[str, ...] = (),
    classify: bool = False,
    onnx: bool = False,
    privacy_from_coco: float | None = None,
    progress: Callable[[str, float], None] | None = None,
    skip_roles: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Blur, detect and classify local frames ``{image_id: path}``; writes the result files and the manifest.

    ``detector_sizes``: full-frame inference sizes per detector (default: each one's configured size; supplements
    with weights included). ``band_roles``: also run on native-resolution tiles of the road band. ``classify``:
    Classifier C on every sign box. ``onnx``: the ONNX exports on ONNX Runtime (CPU) instead of the native weights.
    ``privacy_from_coco``: blur every person and vehicle the vehicle-mask (COCO) model finds at this score or
    above, instead of calling ``privacy`` (uploaded videos, which have no source blur; ADR-018).
    ``skip_roles``: detectors not run because S03 would drop every box they make (``skippable_supplements``);
    recorded in the manifest as ``skipped_roles`` so S03 still applies their effect on the parent model.
    The COCO model runs once, on the unblurred frames, before anything else: a vehicle blurred first could no
    longer be found for the vehicle mask. ``progress(step, fraction)`` is called as the work advances."""
    import cv2

    started = time.time()
    tell = progress or (lambda step, frac: None)
    sizes = detector_sizes or {r: [_entry_imgsz(r, cfg)] for r in detector_roles(cfg)}
    sizes = {r: v for r, v in sizes.items() if r not in skip_roles}
    detectors = {role: load_detector(role, cfg, weights_dir, onnx=onnx) for role in sizes}
    vehicle_rows: list[dict[str, Any]] = []
    coco_boxes: dict[str, list[tuple[str, float, tuple[float, float, float, float]]]] = {}
    vehicle_version = None
    vm = cfg.models.vehicle_mask
    if privacy_from_coco is not None and (
        vm is None or not (vm.onnx_weights if onnx else vm.weights)
    ):
        raise ValueError("the privacy blur from COCO needs the vehicle-mask model")
    if vm is not None and (vm.onnx_weights if onnx else vm.weights):
        vdet = load_vehicle_mask(cfg, weights_dir, onnx=onnx)
        vehicle_version = vdet.version
        vehicles = set(vm.classes)
        blur_classes = {"person", *vehicles} if privacy_from_coco is not None else set()
        cut = min(vm.conf, privacy_from_coco if privacy_from_coco is not None else 1.0)
        floor = {c: (cut if c in vehicles | blur_classes else 1.01) for c in vdet.classes}
        raw_ids = sorted(files)
        for b0 in range(0, len(raw_ids), 64):
            ids = raw_ids[b0 : b0 + 64]
            for image_id, dets in zip(
                ids, vdet.predict([files[i] for i in ids], floor), strict=True
            ):
                for d in dets:
                    x1, y1, x2, y2 = d.box_xyxy
                    if d.class_name in vehicles:
                        vehicle_rows.append({"image_id": image_id, "class_name": d.class_name, "score": d.score,
                                             "x1": x1, "y1": y1, "x2": x2, "y2": y2, "model_version": vdet.version})  # fmt: skip
                    if (
                        privacy_from_coco is not None
                        and d.class_name in blur_classes
                        and d.score >= privacy_from_coco
                    ):
                        # the blur log counts faces and plates: a person is counted as a face, a vehicle as a plate
                        kind = "face" if d.class_name == "person" else "plate"
                        coco_boxes.setdefault(image_id, []).append((kind, d.score, d.box_xyxy))
            tell("vehicles", (b0 + len(ids)) / max(1, len(raw_ids)))
    blurred_dir = out_dir / "blurred"
    blurred_dir.mkdir(parents=True, exist_ok=True)
    priv_rows: list[dict[str, Any]] = []
    paths: list[Path] = []
    for k, (image_id, path) in enumerate(sorted(files.items())):
        img = cv2.imread(str(path))
        if img is None:
            raise OSError(f"cannot read {path}")
        hits = (
            coco_boxes.get(image_id, [])
            if privacy_from_coco is not None
            else (privacy(img) if privacy else [])
        )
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
        if k % 50 == 0:
            tell("privacy", k / max(1, len(files)))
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
            for b0 in range(0, len(paths), 256):
                for dets in det.predict(paths[b0 : b0 + 256], floor):
                    for d in dets:
                        add(d, role, "full", imgsz, det.version)
                tell(f"detect {role}", min(1.0, (b0 + 256) / max(1, len(paths))))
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
    clf = load_classifier("C", cfg, weights_dir, onnx=onnx) if classify else None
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
        tell("signs", 1.0)
    pd.DataFrame(det_rows, columns=DET_COLUMNS).to_parquet(out_dir / "detections_raw.parquet")
    pd.DataFrame(priv_rows, columns=PRIVACY_COLUMNS).to_parquet(out_dir / "privacy_boxes.parquet")
    pd.DataFrame(crop_rows, columns=CROP_COLUMNS).to_parquet(out_dir / "crop_labels_raw.parquet")
    if vehicle_version is not None:
        pd.DataFrame(vehicle_rows, columns=VEHICLE_COLUMNS).to_parquet(
            out_dir / "vehicles_raw.parquet"
        )
    manifest = {
        "bundle": bundle_manifest,
        "n_frames": len(files), "n_downloaded": len(files), "missing": [],
        "privacy_engine": privacy_engine, "n_privacy_boxes": len(priv_rows),
        "detectors": {r: {"version": d.version, "imgsz": sizes[r], "band": r in band_roles} for r, d in detectors.items()},
        "classifiers": {"C": clf.version} if clf is not None else {},
        "vehicle_mask": vehicle_version,
        "backend": "onnx" if onnx else "native", "skipped_roles": sorted(skip_roles),
        "n_crop_labels": len(crop_rows), "n_vehicles": len(vehicle_rows),
        "raw_floor": RAW_FLOOR, "n_detections": len(det_rows), "seconds": round(time.time() - started, 1),
    }  # fmt: skip
    (out_dir / "job_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _entry_imgsz(role: str, cfg: Config) -> int:
    e = cfg.models.supplements.get(role) or cfg.models.registry[role]  # type: ignore[index]
    return int(e.imgsz)
