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
    pd.concat([raw, new], ignore_index=True).to_parquet(raw_path)
    return len(new)
