"""Data for a lamp detector: human-labelled light fixtures to train on, and tunnel images to test on.

* ``openimages``: Open Images V7 images with Street light, Lamp or Light bulb boxes, drawn by people (annotations
  CC BY 4.0, images CC BY 2.0). These are the training labels; no tunnel-specific labels are needed to train.
* ``tunnels``: interior images of road tunnels from Mapillary (CC BY-SA 4.0), for testing only. An image is kept
  when Mapillary's own segmentation shows enough tunnel structure (``construction--structure--tunnel``) and little
  of the camera car's own interior (``void--ego-vehicle``), so flyovers, car interiors and approach roads drop out.
  Whole tunnels are held out. These images carry no lamp labels; a test set needs lamps marked by hand.

Output is COCO format (``<out>/<split>/_annotations.coco.json`` plus images), which RF-DETR trains on directly.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import numpy as np

GRAPH = "https://graph.mapillary.com"
LAMP_VALUE = "object--street-light"
TUNNEL_VALUE = "construction--structure--tunnel"
EGO_VALUE = "void--ego-vehicle"
OPENIMAGES_CLASSES = {"/m/033rq4": "Street light", "/m/0dtln": "Lamp", "/m/0h8l4fh": "Light bulb"}
CC_BY_2 = "https://creativecommons.org/licenses/by/2.0"
OPENIMAGES_URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"


# --------------------------------------------------------------------------------------------
# Mapillary helpers
# --------------------------------------------------------------------------------------------
def _client(token: str) -> httpx.Client:
    return httpx.Client(timeout=120, headers={"Authorization": f"OAuth {token}"})


def _get(client: httpx.Client, url: str, **params: Any) -> Any:
    for attempt in range(4):
        try:
            r = client.get(url, params=params or None)
            if r.status_code == 200:
                return r.json() if "graph.mapillary.com" in url else r.content
        except httpx.HTTPError:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def polygons(geometry_b64: str) -> list[np.ndarray]:
    """Polygons of one Mapillary detection, as arrays of (x, y) in 0..1 image fractions."""
    import mapbox_vector_tile as mvt

    tile = mvt.decode(base64.b64decode(geometry_b64), default_options={"y_coord_down": True})
    out = []
    for layer in tile.values():
        for feat in layer["features"]:
            g = feat["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            for poly in polys:
                out.append(np.asarray(poly[0], dtype=float) / 4096.0)
    return out


def _area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def _xy(lat: float, lon: float, lat0: float) -> tuple[float, float]:
    return lon * 111_320 * math.cos(math.radians(lat0)), lat * 110_540


def _seg_dist(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = (
        0.0
        if dx == dy == 0
        else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    )
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def images_in_tunnel(
    client: httpx.Client, way: dict[str, Any], max_offset_m: float = 15.0
) -> list[dict[str, Any]]:
    """Mapillary images placed within ``max_offset_m`` of an OSM tunnel way (queried along it in ~1 km pieces)."""
    g = way["geometry"]
    lat0 = g[0]["lat"]
    pts = [_xy(p["lat"], p["lon"], lat0) for p in g]
    pieces, cur, run = [], [g[0]], 0.0
    for b, pa, pb in zip(g[1:], pts, pts[1:], strict=False):
        cur.append(b)
        run += math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        if run > 1000:
            pieces.append(cur)
            cur, run = [b], 0.0
    pieces.append(cur)
    seen: dict[str, dict[str, Any]] = {}
    for piece in pieces:
        lats, lons = [p["lat"] for p in piece], [p["lon"] for p in piece]
        bbox = (
            f"{min(lons) - 0.0003},{min(lats) - 0.0003},{max(lons) + 0.0003},{max(lats) + 0.0003}"
        )
        data = (
            _get(
                client,
                f"{GRAPH}/images",
                fields="id,captured_at,sequence,computed_geometry,geometry,camera_type,creator",
                bbox=bbox,
                limit=2000,
            )
            or {}
        )
        for im in data.get("data", []):
            seen[im["id"]] = im
    out = []
    for im in seen.values():
        geom = im.get("computed_geometry") or im.get("geometry")
        if (
            geom
            and min(
                _seg_dist(_xy(geom["coordinates"][1], geom["coordinates"][0], lat0), a, b)
                for a, b in pairwise(pts)
            )
            <= max_offset_m
        ):
            out.append(im)
    return out


def check_interior(
    client: httpx.Client, image_id: str, min_tunnel: float = 0.15, max_ego: float = 0.3
) -> dict[str, Any] | None:
    """Mapillary's segmentation of one image: kept when tunnel structure covers ``min_tunnel`` of the frame and the
    camera car's own interior less than ``max_ego``. Returns the street-light boxes (x1, y1, x2, y2 in fractions)."""
    data = _get(client, f"{GRAPH}/{image_id}/detections", fields="value,geometry") or {}
    tunnel = ego = 0.0
    lamps: list[list[float]] = []
    for d in data.get("data", []):
        if d["value"] not in (TUNNEL_VALUE, EGO_VALUE, LAMP_VALUE):
            continue
        for poly in polygons(d["geometry"]):
            if d["value"] == TUNNEL_VALUE:
                tunnel += _area(poly)
            elif d["value"] == EGO_VALUE:
                ego += _area(poly)
            else:
                (x1, y1), (x2, y2) = poly.min(0), poly.max(0)
                lamps.append([float(x1), float(y1), float(x2), float(y2)])
    if tunnel < min_tunnel or ego > max_ego:
        return None
    return {"tunnel_share": round(tunnel, 3), "ego_share": round(ego, 3), "mapillary_lamps": lamps}


def collect_tunnels(
    tunnels_json: Path,
    coverage_csv: Path,
    out: Path,
    token: str,
    per_tunnel: int,
    n_tunnels: int,
    seed: int,
) -> None:
    """Daylight interior images from the best-covered tunnels (one OSM way per tunnel name), downloaded at 2048 px,
    spread over as many drives (sequences) as the tunnel has. Mapillary's own lamp boxes are kept for comparison."""
    rng = random.Random(seed)
    ways = {w["id"]: w for w in json.loads(tunnels_json.read_text(encoding="utf-8"))["elements"]}
    cov = list(csv.DictReader(coverage_csv.open(encoding="utf-8")))
    cov.sort(key=lambda r: -int(r.get("interior_images") or r.get("images_placed_inside") or 0))
    chosen: list[dict[str, str]] = []
    names: set[str] = set()
    for r in cov:
        if (r["name"] or r["way"]) not in names and len(chosen) < n_tunnels:
            names.add(r["name"] or r["way"])
            chosen.append(r)
    client = _client(token)
    (out / "images").mkdir(parents=True, exist_ok=True)
    index_path = out / "tunnel_images.jsonl"
    done = (
        {json.loads(line)["id"] for line in index_path.open(encoding="utf-8")}
        if index_path.exists()
        else set()
    )
    with index_path.open("a", encoding="utf-8") as index:
        for r in chosen:
            way = ways[int(r["way"])]
            lon0 = way["geometry"][0]["lon"]
            ims = [
                im
                for im in images_in_tunnel(client, way)
                if 7 <= ((im["captured_at"] / 3_600_000) + lon0 / 15) % 24 <= 17.5
            ]
            by_seq: dict[str, list[dict[str, Any]]] = {}
            for im in ims:
                by_seq.setdefault(str(im.get("sequence")), []).append(im)
            for seq in by_seq.values():
                rng.shuffle(seq)
            seqs = list(by_seq.values())
            rng.shuffle(seqs)
            order = [
                s[i]
                for i in range(max((len(s) for s in seqs), default=0))
                for s in seqs
                if i < len(s)
            ]  # one per drive in turn
            kept, tried = 0, 0
            for im in order:
                if kept >= per_tunnel or tried >= 6 * per_tunnel:
                    break
                if im["id"] in done:
                    kept += 1
                    continue
                tried += 1
                info = check_interior(client, im["id"])
                if info is None:
                    continue
                meta = (
                    _get(client, f"{GRAPH}/{im['id']}", fields="thumb_2048_url,thumb_1024_url")
                    or {}
                )
                url = meta.get("thumb_2048_url") or meta.get("thumb_1024_url")
                content = _get(client, url) if url else None
                if not content:
                    continue
                (out / "images" / f"{im['id']}.jpg").write_bytes(content)
                rec = {
                    "id": im["id"],
                    "tunnel": r["name"],
                    "way": r["way"],
                    "sequence": im.get("sequence"),
                    "camera": im.get("camera_type"),
                    "captured_at": im["captured_at"],
                    "creator": (im.get("creator") or {}).get("username", ""),
                    **info,
                }
                index.write(json.dumps(rec) + "\n")
                index.flush()
                kept += 1
            print(f"{r['name'][:30]:30s} drives {len(seqs):3d} kept {kept}", flush=True)


# --------------------------------------------------------------------------------------------
# Open Images
# --------------------------------------------------------------------------------------------
def image_licences(images_meta: Path) -> dict[str, dict[str, str]]:
    """Open Images' per-image record (licence, author, source page), by ImageID."""
    with images_meta.open(encoding="utf-8") as f:
        return {r["ImageID"]: r for r in csv.DictReader(f)}


def collect_openimages(
    train_boxes: Path, images_meta: Path, out: Path, max_images: int, seed: int
) -> None:
    """Images with a light-fixture class, and their boxes (one class: lamp). Group boxes are left out, and so is
    any image not listed under CC BY 2.0 in Open Images' own per-image licence record."""
    boxes: dict[str, list[list[float]]] = {}
    with train_boxes.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        col = {k: i for i, k in enumerate(header)}
        for row in reader:
            if row[col["LabelName"]] in OPENIMAGES_CLASSES and row[col["IsGroupOf"]] == "0":
                boxes.setdefault(row[col["ImageID"]], []).append(
                    [
                        float(row[col["XMin"]]),
                        float(row[col["YMin"]]),
                        float(row[col["XMax"]]),
                        float(row[col["YMax"]]),
                    ]
                )
    meta = image_licences(images_meta)
    ids = sorted(i for i in boxes if meta.get(i, {}).get("License", "").rstrip("/") == CC_BY_2)
    print(
        f"Open Images: {len(boxes)} images with a lamp class, {len(ids)} of them CC BY 2.0",
        flush=True,
    )
    random.Random(seed).shuffle(ids)
    ids = ids[:max_images]
    (out / "images").mkdir(parents=True, exist_ok=True)

    def fetch(i: str) -> str | None:
        p = out / "images" / f"{i}.jpg"
        if p.exists():
            return i
        for _ in range(3):
            try:
                r = httpx.get(OPENIMAGES_URL.format(i), timeout=60)
                if r.status_code == 200:
                    p.write_bytes(r.content)
                    return i
            except httpx.HTTPError:
                time.sleep(2)
        return None

    with ThreadPoolExecutor(16) as ex:
        got = [i for i in ex.map(fetch, ids) if i]
    # 5 % to pick the best epoch; the real test is the hand-marked tunnel set
    n_valid = max(1, len(got) // 20)
    records: list[dict[str, Any]] = [
        {"id": i, "split": "valid" if k < n_valid else "train", "boxes": boxes[i]}
        for k, i in enumerate(got)
    ]
    with (out / "openimages.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with (out / "ATTRIBUTION.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "author", "source", "licence"])
        for r in records:
            m = meta[r["id"]]
            w.writerow(
                [r["id"], m.get("Author", ""), m.get("OriginalLandingURL", ""), m["License"]]
            )
    print(f"Open Images: downloaded {len(got)} (box annotations CC BY 4.0)", flush=True)
    to_coco(records, out / "images", out / "coco")


# --------------------------------------------------------------------------------------------
# COCO export
# --------------------------------------------------------------------------------------------
def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-12)


def to_coco(records: list[dict[str, Any]], images_dir: Path, out: Path) -> None:
    """COCO files per split (train / valid / test), one category: lamp."""
    from PIL import Image

    by_split: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_split.setdefault(r["split"], []).append(r)
    for split, recs in by_split.items():
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        images: list[dict[str, Any]] = []
        anns: list[dict[str, Any]] = []
        for n, r in enumerate(recs, 1):
            src = images_dir / f"{r['id']}.jpg"
            with Image.open(src) as im:
                w, h = im.size
            (d / src.name).write_bytes(src.read_bytes())
            images.append({"id": n, "file_name": src.name, "width": w, "height": h})
            for b in r["boxes"]:
                x, y, bw, bh = b[0] * w, b[1] * h, (b[2] - b[0]) * w, (b[3] - b[1]) * h
                anns.append(
                    {
                        "id": len(anns) + 1,
                        "image_id": n,
                        "category_id": 1,
                        "bbox": [x, y, bw, bh],
                        "area": bw * bh,
                        "iscrowd": 0,
                    }
                )
        coco = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": 1, "name": "lamp", "supercategory": "light"}],
        }
        (d / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
        print(f"{split}: {len(images)} images, {len(anns)} lamps", flush=True)


def main(argv: list[str] | None = None) -> int:
    from dotenv import dotenv_values

    ap = argparse.ArgumentParser(prog="python -m raasta.tunnel.dataset")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tunnels")
    t.add_argument("--tunnels-json", type=Path, default=Path("data/raw/tunnels/NO_tunnels.json"))
    t.add_argument("--coverage", type=Path, default=Path("data/raw/tunnels/NO_interior.csv"))
    t.add_argument("--out", type=Path, default=Path("data/raw/lamps/tunnels"))
    t.add_argument("--per-tunnel", type=int, default=6)
    t.add_argument("--tunnels", type=int, default=14)
    o = sub.add_parser("openimages")
    o.add_argument("--train-boxes", type=Path, default=Path("data/raw/openimages/train_boxes.csv"))
    o.add_argument(
        "--images-meta", type=Path, default=Path("data/raw/openimages/train_images_meta.csv")
    )
    o.add_argument("--out", type=Path, default=Path("data/raw/lamps/openimages"))
    o.add_argument("--max-images", type=int, default=8000)
    for p in (t, o):
        p.add_argument("--seed", type=int, default=20261022)
    args = ap.parse_args(argv)
    if args.cmd == "tunnels":
        token = dotenv_values(".env").get("MAPILLARY_TOKEN") or ""
        collect_tunnels(
            args.tunnels_json,
            args.coverage,
            args.out,
            token,
            args.per_tunnel,
            args.tunnels,
            args.seed,
        )
    else:
        collect_openimages(args.train_boxes, args.images_meta, args.out, args.max_images, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
