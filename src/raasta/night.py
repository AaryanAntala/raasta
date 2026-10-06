"""Night pass (PLAN F11), a capability demonstration: how conspicuous are the signs in a headlight-lit survey.

For every sign box in a night frame this measures the luminance of the sign face against the ring of road scene
around it, and the share of near-saturated pixels. These are **relative brightness figures from one camera and one
drive**. They are not retroreflectivity (cd/lx/m2, IRC:67 Table 6.6): that needs a calibrated sensor, known
headlight geometry and distance. No limit is applied and no finding is raised from them; the lowest-ranked signs are
listed for an engineer to look at.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RING = 0.6  # the ring reaches this share of the box size beyond each side
MIN_SIDE_PX = 24  # smaller boxes have too few pixels to measure


def sign_brightness(
    gray: np.ndarray, box: tuple[float, float, float, float]
) -> dict[str, float] | None:
    """Face luminance (mean of the brightest quarter of the box), ring luminance (median), their ratio, and the
    share of near-saturated pixels, for one box on an 8-bit grey frame. ``None`` for boxes too small to measure."""
    h, w = gray.shape
    x1, y1, x2, y2 = (round(v) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < MIN_SIDE_PX or y2 - y1 < MIN_SIDE_PX:
        return None
    face = gray[y1:y2, x1:x2].astype(float).ravel()
    bw, bh = x2 - x1, y2 - y1
    ox1, oy1 = max(0, int(x1 - RING * bw)), max(0, int(y1 - RING * bh))
    ox2, oy2 = min(w, int(x2 + RING * bw)), min(h, int(y2 + RING * bh))
    mask = np.ones((oy2 - oy1, ox2 - ox1), bool)
    mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False
    ring = gray[oy1:oy2, ox1:ox2][mask].astype(float)
    if ring.size < 50:
        return None
    top = np.sort(face)[-max(1, face.size // 4) :]
    face_l, ring_l = float(top.mean()), float(np.median(ring))
    return {
        "face_luminance": round(face_l, 1), "ring_luminance": round(ring_l, 1),
        "contrast_ratio": round((face_l + 1.0) / (ring_l + 1.0), 2),
        "saturated_share": round(float((face >= 250).mean()), 3),
    }  # fmt: skip


def measure_run(run_dir: Path) -> pd.DataFrame:
    """One row per measurable sign detection of a run (night frames only), with its brightness figures."""
    import cv2

    det = pd.read_parquet(run_dir / "S03_detect" / "detections.parquet")
    qc = pd.read_parquet(run_dir / "S01_ingest" / "images_qc.parquet")
    night = set(qc.loc[qc["is_night"] & qc["keep"], "image_id"])
    signs = det[(det["class_name"] == "traffic_sign") & det["image_id"].isin(night)]
    rows: list[dict[str, Any]] = []
    for iid, g in signs.groupby("image_id"):
        img = cv2.imread(
            str(run_dir / "S02_blur" / "images_blurred" / f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE
        )
        if img is None:
            continue
        for r in g.itertuples():
            m = sign_brightness(img, (r.x1, r.y1, r.x2, r.y2))
            if m:
                rows.append(
                    {"det_id": r.det_id, "image_id": iid, "score": round(float(r.score), 3), **m}
                )
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame, n_night_frames: int, n_signs: int) -> dict[str, Any]:
    q = (
        table["contrast_ratio"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).tolist()
        if len(table)
        else []
    )
    return {
        "night_frames": n_night_frames, "sign_boxes": n_signs, "measured": len(table),
        "contrast_ratio_p10_p25_p50_p75_p90": q,
        "share_saturated_faces": round(float((table["saturated_share"] > 0.2).mean()), 3) if len(table) else None,
        "note": "Relative brightness from one camera; not a retroreflectivity measurement and no limit is applied.",
    }  # fmt: skip
