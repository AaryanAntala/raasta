"""Training labels for classes with no open dataset, taken from Mapillary's own per-image segmentation.

Mapillary runs a segmentation model over every image and serves the result through ``/{image_id}/detections``
(polygons in a base64 vector tile, 4096 units across the image). Those polygons are model output, not human labels,
so a detector trained on them is a distilled model of Mapillary's: it inherits their errors and is audited on
corridors it never saw. Imagery and detections are CC BY-SA 4.0 (tier ``poc``).

Classes: ``crash_barrier`` (guard rail, concrete block, road median barrier) and ``drain`` (catch basin).
"""

from __future__ import annotations

import base64
import logging
import random
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np

log = logging.getLogger(__name__)

DETECTIONS = "https://graph.mapillary.com/{id}/detections"
EXTENT = 4096.0
CLASS_MAP = {
    "construction--barrier--guard-rail": "crash_barrier",
    "construction--barrier--concrete-block": "crash_barrier",
    "construction--barrier--road-median": "crash_barrier",
    "object--catch-basin": "drain",
}
CLASSES = ["crash_barrier", "drain"]
MIN_SIDE_FRAC = 0.012  # boxes narrower or shorter than this share of the image are noise


def polygon_boxes(geometry_b64: str) -> list[tuple[float, float, float, float]]:
    """Boxes ``(x1, y1, x2, y2)`` in 0..1 image fractions, one per polygon of a detection's vector tile."""
    import mapbox_vector_tile as mvt

    tile = mvt.decode(base64.b64decode(geometry_b64), default_options={"y_coord_down": True})
    out = []
    for layer in tile.values():
        for feat in layer["features"]:
            g = feat["geometry"]
            rings = (
                g["coordinates"]
                if g["type"] == "Polygon"
                else [r for p in g["coordinates"] for r in p]
            )
            pts = np.array([p for ring in rings for p in ring], dtype=float)
            if len(pts):
                x1, y1 = pts.min(0) / EXTENT
                x2, y2 = pts.max(0) / EXTENT
                out.append((float(x1), float(y1), float(x2), float(y2)))
    return out


def labels_for(
    token: str, image_id: str, client: httpx.Client, retries: int = 3
) -> list[tuple[str, tuple[float, float, float, float]]] | None:
    """``[(class, box)]`` for the target classes of one image, ``None`` if the request kept failing."""
    for _ in range(retries):
        try:
            r = client.get(
                DETECTIONS.format(id=image_id),
                params={"access_token": token, "fields": "value,geometry"},
            )
        except httpx.TransportError:
            continue
        if r.status_code == 200:
            found = []
            for d in r.json().get("data", []):
                cls = CLASS_MAP.get(d["value"])
                if cls:
                    found += [(cls, b) for b in polygon_boxes(d["geometry"])]
            return found
        if r.status_code not in (429, 500, 502, 503, 504):
            return None
    return None


def keep_box(b: tuple[float, float, float, float]) -> bool:
    return (b[2] - b[0]) >= MIN_SIDE_FRAC and (b[3] - b[1]) >= MIN_SIDE_FRAC


def collect(
    token: str, image_ids: Iterable[str], workers: int = 8
) -> dict[str, list[tuple[str, tuple[float, float, float, float]]]]:
    """Target labels for many images (images whose request failed are left out)."""
    ids = list(image_ids)
    with httpx.Client(timeout=60) as client, ThreadPoolExecutor(workers) as pool:
        res = list(pool.map(lambda i: labels_for(token, i, client), ids))
    return {
        i: [(c, b) for c, b in r if keep_box(b)]
        for i, r in zip(ids, res, strict=True)
        if r is not None
    }


def yolo_lines(labels: list[tuple[str, tuple[float, float, float, float]]]) -> list[str]:
    lines = []
    for cls, (x1, y1, x2, y2) in labels:
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
        lines.append(
            f"{CLASSES.index(cls)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
        )
    return lines


def split_by_area(areas: list[str], val_share: float = 0.2, seed: int = 0) -> set[str]:
    """Whole areas go to validation, so a road seen in training is never in validation."""
    names = sorted(set(areas))
    random.Random(seed).shuffle(names)
    return set(names[: max(1, round(len(names) * val_share))])


def write_dataset(
    root: Path,
    items: list[dict[str, Any]],
    val_areas: set[str],
) -> dict[str, int]:
    """``items``: dicts with ``image_id``, ``area``, ``path`` (a local jpg) and ``labels``; writes the YOLO tree."""
    import shutil

    counts = {"train": 0, "val": 0}
    for it in items:
        split = "val" if it["area"] in val_areas else "train"
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(it["path"], root / "images" / split / f"{it['image_id']}.jpg")
        (root / "labels" / split / f"{it['image_id']}.txt").write_text(
            "\n".join(yolo_lines(it["labels"]))
        )
        counts[split] += 1
    (root / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    )
    return counts


# Indian highways away from the evaluation corridors (NH-48 Delhi-Manesar, NH-352 Rohtak): (area, lat, lon) of a
# 0.08 degree tile (about 9 km) centred on the road.
AREAS = [
    ("mumbai_pune_1", 18.95, 73.20), ("mumbai_pune_2", 18.80, 73.40), ("mumbai_pune_3", 18.70, 73.60),
    ("yamuna_1", 28.40, 77.55), ("yamuna_2", 28.00, 77.80), ("yamuna_3", 27.50, 77.95),
    ("delhi_meerut_1", 28.65, 77.35), ("delhi_meerut_2", 28.80, 77.50),
    ("bengaluru_mysuru_1", 12.75, 77.35), ("bengaluru_mysuru_2", 12.55, 77.00), ("bengaluru_mysuru_3", 12.40, 76.75),
    ("hyderabad_orr_1", 17.40, 78.35), ("hyderabad_orr_2", 17.30, 78.55), ("hyderabad_orr_3", 17.45, 78.60),
    ("ahmedabad_vadodara_1", 22.80, 72.90), ("ahmedabad_vadodara_2", 22.55, 73.10),
    ("chennai_bengaluru_1", 13.00, 79.60), ("chennai_bengaluru_2", 12.95, 79.20),
    ("pune_satara_1", 18.35, 73.85), ("pune_satara_2", 17.85, 74.05),
    ("jaipur_delhi_south_1", 27.90, 76.30), ("jaipur_delhi_south_2", 27.70, 76.20),
    ("nagpur_hyderabad_1", 19.00, 79.00), ("kolkata_kharagpur_1", 22.50, 87.60),
]  # fmt: skip


def build(
    root: Path,
    cache: Path,
    token: str,
    per_area: int = 400,
    max_side: int = 1280,
    seed: int = 0,
) -> dict[str, Any]:
    """List, label, download and write a YOLO dataset; returns counts (per class, per split, per area)."""
    import cv2
    from shapely.geometry import box as sbox

    from raasta.sources.mapillary import MapillarySource

    src = MapillarySource(cache, token)
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"areas": {}}
    for name, lat, lon in AREAS:
        try:
            lst = src.list_images(sbox(lon - 0.04, lat - 0.04, lon + 0.04, lat + 0.04), limit=2000)
        except Exception as exc:  # an area without coverage or a failed tile does not stop the rest
            log.warning("area %s skipped: %s", name, exc)
            continue
        lst = lst[(lst["camera_type"] == "perspective") & (lst["width"] >= 1280)]
        ids = list(lst["image_id"])
        rng.shuffle(ids)
        ids = ids[: per_area * 2]
        labs = collect(token, ids)
        pos = [i for i in ids if labs.get(i)]
        neg = [i for i in ids if i in labs and not labs[i]]
        chosen = pos[:per_area] + neg[: max(20, per_area // 8)]
        paths = src.fetch_many(
            chosen, urls=dict(zip(lst["image_id"], lst["thumb_url"], strict=True))
        )
        n = 0
        for i in chosen:
            if i not in paths:
                continue
            im = cv2.imread(str(paths[i]))
            if im is None:
                continue
            h, w = im.shape[:2]
            if max(h, w) > max_side:
                s = max_side / max(h, w)
                im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                small = paths[i].with_name(f"{i}_s.jpg")
                cv2.imwrite(str(small), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
                paths[i] = small
            items.append({"image_id": i, "area": name, "path": paths[i], "labels": labs[i]})
            n += 1
        stats["areas"][name] = {
            "listed": len(lst),
            "labelled": len(labs),
            "positive": len(pos),
            "kept": n,
        }
        log.info("%s %s", name, stats["areas"][name])
    val = split_by_area([it["area"] for it in items])
    stats["split"] = write_dataset(root, items, val)
    stats["val_areas"] = sorted(val)
    cls: dict[str, int] = {}
    for it in items:
        for c, _ in it["labels"]:
            cls[c] = cls.get(c, 0) + 1
    stats["boxes"] = cls
    return stats
