"""Run one supplementary detector over a corridor's frames and add its raw boxes to the imported GPU result.

For a detector trained after a corridor's GPU job was run (ADR-021): the corridor's blurred frames (S02) go through
the detector at its configured size, and its rows replace any earlier rows of the same model in
``data/gpu/<corridor>/detections_raw.parquet``. S03 then reads them like any other detector's.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from raasta.core.config import Config
from raasta.models.batch_job import RAW_FLOOR
from raasta.models.registry import load_detector


def add_supplement(
    run_dir: Path,
    gpu_dir: Path,
    cfg: Config,
    weights_dir: Path,
    role: str,
    *,
    onnx: bool = False,
    progress: Callable[[float], None] | None = None,
) -> int:
    """Detect with ``role`` on every kept frame of the run; returns the number of boxes added."""
    qc = pd.read_parquet(run_dir / "S01_ingest" / "images_qc.parquet")
    ids = list(qc.loc[qc["keep"], "image_id"])
    frames = run_dir / "S02_blur" / "images_blurred"
    paths = [frames / f"{i}.jpg" for i in ids]
    det = load_detector(role, cfg, weights_dir, onnx=onnx)
    floor = dict.fromkeys(det.classes, RAW_FLOOR)
    rows = []
    for b0 in range(0, len(paths), 64):
        for dets in det.predict(paths[b0 : b0 + 64], floor):
            for d in dets:
                x1, y1, x2, y2 = d.box_xyxy
                rows.append({
                    "image_id": d.image_id, "model": role, "mode": "full", "imgsz": int(det.imgsz),  # type: ignore[attr-defined]
                    "class_id": d.class_id, "class_name": d.class_name, "score": d.score,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2, "model_version": det.version,
                })  # fmt: skip
        if progress:
            progress(min(1.0, (b0 + 64) / max(1, len(paths))))
    raw_path = gpu_dir / "detections_raw.parquet"
    raw = pd.read_parquet(raw_path)
    raw = raw[raw["model"] != role]
    new = pd.DataFrame(rows, columns=[*raw.columns.drop("raw_id", errors="ignore")])
    start = len(raw)
    new.insert(
        0, "raw_id", [f"r{start + k:08d}x" for k in range(len(new))]
    )  # distinct from the GPU job's ids
    all_raw = pd.concat([raw, new], ignore_index=True)
    all_raw.to_parquet(raw_path)
    _classify_signs(
        new,
        frames,
        cfg,
        weights_dir,
        onnx,
        raw_path.with_name("crop_labels_raw.parquet"),
        set(all_raw["raw_id"]),
    )
    return len(new)


def _classify_signs(
    new: pd.DataFrame,
    frames: Path,
    cfg: Config,
    weights_dir: Path,
    onnx: bool,
    path: Path,
    live: set[str],
) -> None:
    """Sign types (Classifier C) for the traffic-sign boxes just added; crop labels of boxes no longer in the result go."""
    import cv2

    from raasta.models.crops import square_crop
    from raasta.models.registry import load_classifier

    signs = new[new["class_name"] == "traffic_sign"]
    if signs.empty:
        return
    clf = load_classifier("C", cfg, weights_dir, onnx=onnx)
    rows = []
    for image_id, g in signs.groupby("image_id", sort=True):
        img = cv2.imread(str(frames / f"{image_id}.jpg"))
        crops = [square_crop(img, (r.x1, r.y1, r.x2, r.y2)) for r in g.itertuples()]
        for r, (label, score) in zip(g.itertuples(), clf.predict(crops), strict=True):
            rows.append({"raw_id": r.raw_id, "image_id": image_id, "classifier": "C", "label": label,
                         "score": score, "model_version": clf.version})  # fmt: skip
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=list(rows[0]))
    old = old[
        old["raw_id"].isin(live) & ~old["raw_id"].isin(set(new["raw_id"]))
    ]  # not stale rows that share a new id
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_parquet(path)
