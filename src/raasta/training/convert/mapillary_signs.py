"""Traffic-sign labels for Indian highway frames, from Mapillary's own per-image detections (CC BY-SA 4.0, tier poc).

Positives are ``object--traffic-sign--front``. Advertisement, store and banner boards are counted but left unlabelled on
purpose: in the 8 October 2026 human audit these (and shop boards, vehicle rears) were most of the wrong sign boxes, and an
unlabelled board in a training image teaches the detector that it is background. Direction and information boards are
also left unlabelled (the audit judged gantry boards wrong). Like all Mapillary detections these are model output, not
human labels: they miss small signs, so recall on small signs may suffer and is checked on the audited boxes.
"""

from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from raasta.training.convert.mapillary_distill import DETECTIONS, MIN_SIDE_FRAC, polygon_boxes

log = logging.getLogger(__name__)
POSITIVE = "object--traffic-sign--front"
BACKGROUND = (
    "object--sign--advertisement",
    "object--sign--store",
    "object--banner",
    "object--traffic-sign--direction-front",
    "object--sign--information",
)


def sign_boxes(
    token: str, image_id: str, client: httpx.Client, retries: int = 3
) -> tuple[list[tuple[float, float, float, float]], Counter[str]] | None:
    """Sign boxes (0..1 fractions) of one image and a count of the background boards seen; None if the request kept failing."""
    for _ in range(retries):
        try:
            r = client.get(
                DETECTIONS.format(id=image_id),
                params={"access_token": token, "fields": "value,geometry"},
            )
        except httpx.TransportError:
            continue
        if r.status_code == 200:
            boxes: list[tuple[float, float, float, float]] = []
            other: Counter[str] = Counter()
            for d in r.json().get("data", []):
                if d["value"] == POSITIVE:
                    boxes += [
                        b
                        for b in polygon_boxes(d["geometry"])
                        if b[2] - b[0] >= MIN_SIDE_FRAC and b[3] - b[1] >= MIN_SIDE_FRAC
                    ]
                elif d["value"] in BACKGROUND:
                    other[d["value"]] += 1
            return boxes, other
        if r.status_code not in (429, 500, 502, 503, 504):
            return None
    return None


def write_labels(token: str, images_root: Path, out: Path, workers: int = 8) -> dict[str, object]:
    """For every ``images_root/<split>/<id>.jpg`` write ``out/<split>/<id>.txt`` (class 0 = traffic_sign)."""
    items = [(p.parent.name, p.stem) for p in sorted(images_root.glob("*/*.jpg"))]
    with httpx.Client(timeout=60) as client, ThreadPoolExecutor(workers) as pool:
        res = list(pool.map(lambda it: sign_boxes(token, it[1], client), items))
    stats: Counter[str] = Counter()
    for (split, iid), r in zip(items, res, strict=True):
        if r is None:
            stats["failed"] += 1
            continue
        boxes, other = r
        (out / split).mkdir(parents=True, exist_ok=True)
        lines = []
        for x1, y1, x2, y2 in boxes:
            x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
            lines.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        (out / split / f"{iid}.txt").write_text("\n".join(lines))
        stats[f"images_{split}"] += 1
        stats["images_with_signs"] += bool(boxes)
        stats["sign_boxes"] += len(boxes)
        for k, v in other.items():
            stats[k] += v
    return dict(stats)
