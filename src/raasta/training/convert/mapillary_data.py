"""Signs, crash barriers and sign-type crops from Mapillary on Indian highways (commercial rebuild plan).

Mapillary imagery, its per-image detections and its map features are CC BY-SA 4.0: commercial use is allowed with the
attribution "© Mapillary contributors, CC BY-SA" (docs/licences.md). The detections are Mapillary's own model output,
not human labels, so the detectors trained on them inherit Mapillary's misses (small, distant signs) and are judged
on held-out areas and on the 8 October field audit.

Areas are ``mapillary_distill.AREAS``: Indian highways away from the evaluation corridors (NH-48 Delhi-Manesar,
NH-352 Rohtak). Whole areas go to one split (hash of the area name, seed 0), so a road seen in training is never in
validation or test.

``collect`` lists each area's images (perspective, at least 1280 px wide), fetches Mapillary's detections of a random
sample once and caches them per image (``<cache>/detections/<id>.json``: every detected value with its boxes), and
downloads the images that show a sign or a barrier plus some without either. ``build_detector`` then writes one
single-class YOLO dataset from the cache:

- ``traffic_sign``: ``object--traffic-sign--front`` only. Advertisement, shop and banner boards, direction boards and
  information boards stay unlabelled on purpose: the 8 October human audit found them to be most of the wrong sign
  boxes, so the detector must learn them as background;
- ``crash_barrier``: guard rails, concrete blocks and road-median barriers.

DORIE (CC BY 4.0) images of the same class are added with their official splits.

``collect_sign_types`` reads the traffic signs Mapillary has mapped in each area (a sign type per map feature, in the
same naming as MTSD, so ``sign_types.sign_type_of`` gives the IRC type), fetches the detections each feature was built from
and cuts square crops (``models.crops.square_crop``) for the sign-type classifier, at most ``per_feature`` per sign.
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from raasta.training.convert.common import Box, ImageRecord, Manifest, split_of, write_yolo_dataset
from raasta.training.convert.mapillary_distill import AREAS, MIN_SIDE_FRAC, polygon_boxes

log = logging.getLogger(__name__)

GRAPH = "https://graph.mapillary.com"
LICENCE = "CC-BY-SA-4.0"
ATTRIBUTION = "© Mapillary contributors, CC BY-SA"
SEED = 0
AREA_RATIOS = (0.7, 0.15, 0.15)
RESIZE_MAX_SIDE = 1920
SIGN = "object--traffic-sign--front"
BARRIERS = (
    "construction--barrier--guard-rail",
    "construction--barrier--concrete-block",
    "construction--barrier--road-median",
)
CLASS_VALUES = {"traffic_sign": (SIGN,), "crash_barrier": BARRIERS}
RETRY = (429, 500, 502, 503, 504)


def area_split(area: str) -> str:
    return split_of(f"mapillary_area/{area}", SEED, AREA_RATIOS)


class Graph:
    """Mapillary Graph API reads with retries; the token never appears in a log line."""

    def __init__(self, token: str, client: httpx.Client | None = None, retries: int = 4) -> None:
        if not token:
            raise RuntimeError("MAPILLARY_TOKEN is not set (put it in .env, never in chat or git)")
        self._token, self.retries = token, retries
        self.client = client or httpx.Client(timeout=60.0, follow_redirects=True)

    def get(self, path: str, **params: Any) -> Any:
        import time

        for attempt in range(self.retries + 1):
            try:
                r = self.client.get(
                    f"{GRAPH}/{path}", params={"access_token": self._token, **params}
                )
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
            else:
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in RETRY or attempt == self.retries:
                    raise httpx.HTTPStatusError(
                        f"Mapillary {path.split('/')[-1] or path}: HTTP {r.status_code}",
                        request=r.request,
                        response=r,
                    )
            time.sleep(min(30.0, 1.5 * 2**attempt))
        raise AssertionError("unreachable")


def detections_of(graph: Graph, image_id: str) -> list[dict[str, Any]]:
    """Every detection of one image as ``{"value", "boxes"}`` (boxes as 0..1 fractions)."""
    doc = graph.get(f"{image_id}/detections", fields="value,geometry")
    return [
        {"value": d["value"], "boxes": polygon_boxes(d["geometry"])} for d in doc.get("data", [])
    ]


def boxes_for(
    dets: Iterable[dict[str, Any]], values: Iterable[str]
) -> list[tuple[float, float, float, float]]:
    want = set(values)
    return [
        (b[0], b[1], b[2], b[3])
        for d in dets
        if d["value"] in want
        for b in d["boxes"]
        if b[2] - b[0] >= MIN_SIDE_FRAC and b[3] - b[1] >= MIN_SIDE_FRAC
    ]


@dataclass
class Collected:
    areas: dict[str, dict[str, int]]
    images: dict[str, str]  # image id -> area


def collect(
    cache: Path, token: str, per_area: int = 300, sample_factor: int = 3, workers: int = 8,
    areas: Iterable[tuple[str, float, float]] = AREAS, tell: Callable[[str], None] = log.info,
) -> Collected:  # fmt: skip
    """Detections for up to ``sample_factor * per_area`` images per area; downloads up to ``per_area`` images with a
    sign and ``per_area`` with a barrier (an image can be both), plus ``per_area // 8`` with neither."""
    from shapely.geometry import box as sbox

    from raasta.sources.mapillary import MapillarySource

    src = MapillarySource(cache / "images", token)
    graph = Graph(token)
    det_dir = cache / "detections"
    det_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    out = Collected({}, {})
    index_path = cache / "index.json"
    for name, lat, lon in areas:
        try:
            lst = src.list_images(sbox(lon - 0.04, lat - 0.04, lon + 0.04, lat + 0.04), limit=2000)
        except (
            Exception
        ) as exc:  # one area without coverage or a failed listing does not stop the rest
            tell(f"area {name} skipped: {type(exc).__name__}")
            continue
        lst = lst[(lst["camera_type"] == "perspective") & (lst["width"] >= 1280)]
        ids = sorted(lst["image_id"])
        rng.shuffle(ids)
        ids = ids[: per_area * sample_factor]

        def one(i: str) -> tuple[str, list[dict[str, Any]] | None]:
            path = det_dir / f"{i}.json"
            if path.exists():
                return i, json.loads(path.read_text(encoding="utf-8"))
            try:
                dets = detections_of(graph, i)
            except Exception:
                return i, None
            path.write_text(json.dumps(dets), encoding="utf-8")
            return i, dets

        with ThreadPoolExecutor(workers) as pool:
            dets = {i: d for i, d in pool.map(one, ids) if d is not None}
        sign = [i for i in ids if i in dets and boxes_for(dets[i], CLASS_VALUES["traffic_sign"])]
        barrier = [
            i for i in ids if i in dets and boxes_for(dets[i], CLASS_VALUES["crash_barrier"])
        ]
        neither = [i for i in ids if i in dets and i not in set(sign) | set(barrier)]
        chosen = sorted(
            set(sign[:per_area]) | set(barrier[:per_area]) | set(neither[: per_area // 8])
        )
        urls = dict(zip(lst["image_id"], lst["thumb_url"], strict=True))
        got = src.fetch_many(chosen, urls=urls)
        for i in got:
            out.images[i] = name
        out.areas[name] = {"listed": len(lst), "with_detections": len(dets), "sign": len(sign),
                           "barrier": len(barrier), "downloaded": len(got)}  # fmt: skip
        tell(f"{name} {out.areas[name]}")
        index_path.write_text(
            json.dumps({"areas": out.areas, "images": out.images}, indent=1), encoding="utf-8"
        )
    return out


def load_index(cache: Path) -> Collected:
    doc = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    return Collected(doc["areas"], doc["images"])


def mapillary_records(cache: Path, cls: str) -> list[ImageRecord]:
    """One record per downloaded image, with its ``cls`` boxes (none: a background image), split by area."""
    idx = load_index(cache)
    recs = []
    for image_id, area in sorted(idx.images.items()):
        path = cache / "images" / f"{image_id}.jpg"
        dets = json.loads((cache / "detections" / f"{image_id}.json").read_text(encoding="utf-8"))
        w, h = _image_size(path)
        boxes = [
            Box(cls, x1 * w, y1 * h, x2 * w, y2 * h)
            for x1, y1, x2, y2 in boxes_for(dets, CLASS_VALUES[cls])
        ]
        recs.append(ImageRecord(f"mly_{image_id}", path, w, h, f"mapillary_area/{area}", "mapillary", boxes,
                                area_split(area)))  # fmt: skip
    return recs


def _image_size(path: Path) -> tuple[int, int]:
    """``(width, height)`` from the file header."""
    from PIL import Image

    with Image.open(path) as im:
        return int(im.width), int(im.height)


def build_detector(cache: Path, dorie_root: Path | None, out: Path, cfg: Any, cls: str) -> Manifest:
    """``cls`` dataset: Mapillary images of the collected areas plus, when given, DORIE's images of the class."""
    from raasta.training.convert import dorie

    recs = mapillary_records(cache, cls)
    sources, licences = [f"Mapillary ({ATTRIBUTION})"], [f"Mapillary: {LICENCE}"]
    if dorie_root is not None:
        d_recs, _ = dorie.read_records(dorie_root, cfg)
        recs += dorie.only(d_recs, [cls])
        entry = cfg.taxonomy.datasets[dorie.NAME]
        sources.append(entry.source)
        licences.append(f"DORIE: {entry.licence}")
    n_area = Counter(area_split(a) for a in set(load_index(cache).images.values()))
    return write_yolo_dataset(
        recs, [cls], out, name=f"mapillary_dorie_{cls}", version="1", source="; ".join(sources),
        licence=" | ".join(licences), licence_tier="production", role="B", seed=SEED, link=False,
        resize_max_side=RESIZE_MAX_SIDE,
        notes=[f"Mapillary detections ({', '.join(CLASS_VALUES[cls])}) as labels; whole areas per split "
               f"({dict(n_area)} areas). DORIE official splits. Downscaled to {RESIZE_MAX_SIDE} px."],
    )  # fmt: skip


# ----------------------------------------------------------------------------- sign-type crops


def map_features(graph: Graph, lat: float, lon: float, half: float = 0.04) -> list[dict[str, Any]]:
    """Traffic signs mapped in a square around ``(lat, lon)``; tiles that return a full page are split in four."""
    out: dict[str, dict[str, Any]] = {}

    def query(w: float, s: float, e: float, n: float, depth: int = 0) -> None:
        data = graph.get("map_features", bbox=f"{w:.6f},{s:.6f},{e:.6f},{n:.6f}",
                         fields="id,object_value,object_type", limit=2000).get("data", [])  # fmt: skip
        if len(data) >= 2000 and depth < 6:
            mx, my = (w + e) / 2, (s + n) / 2
            for q in ((w, s, mx, my), (mx, s, e, my), (w, my, mx, n), (mx, my, e, n)):
                query(*q, depth + 1)
            return
        for f in data:
            out[str(f["id"])] = f

    step = 0.04  # 0.04 x 0.04 deg tiles, under the API's 0.01 deg^2 limit
    w0, s0 = lon - half, lat - half
    k = max(1, round(2 * half / step))
    for i in range(k):
        for j in range(k):
            query(w0 + i * step, s0 + j * step, w0 + (i + 1) * step, s0 + (j + 1) * step)
    return list(out.values())


def collect_sign_types(
    cache: Path, token: str, per_feature: int = 3, max_per_type: int = 3000, min_side_px: int = 24,
    workers: int = 8, areas: Iterable[tuple[str, float, float]] = AREAS, tell: Callable[[str], None] = log.info,
) -> dict[str, Any]:  # fmt: skip
    """Square crops ``<cache>/crops/<split>/<sign type>/<feature>_<image>.jpg`` of mapped traffic signs."""
    import cv2

    from raasta.models.crops import square_crop
    from raasta.sources.mapillary import MapillarySource
    from raasta.training.convert.sign_types import sign_type_of

    graph = Graph(token)
    src = MapillarySource(cache / "images", token)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    seen_types: Counter[str] = Counter()
    rng = random.Random(SEED)
    for name, lat, lon in areas:
        split = area_split(name)
        try:
            feats = [
                f
                for f in map_features(graph, lat, lon)
                if sign_type_of(f.get("object_value", "")) is not None
            ]
        except Exception as exc:
            tell(f"area {name} signs skipped: {type(exc).__name__}")
            continue
        rng.shuffle(feats)

        def dets(f: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            try:
                d = graph.get(f"{f['id']}/detections", fields="image,geometry").get("data", [])
            except Exception:
                d = []
            return f, d

        jobs: list[tuple[str, str, str, tuple[float, float, float, float]]] = []
        with ThreadPoolExecutor(workers) as pool:
            for f, ds in pool.map(dets, feats):
                kind = sign_type_of(f["object_value"])
                assert kind is not None
                if seen_types[kind] >= max_per_type:
                    continue
                taken = 0
                for d in ds:
                    image = (
                        d.get("image", {}).get("id")
                        if isinstance(d.get("image"), dict)
                        else d.get("image")
                    )
                    boxes = polygon_boxes(d["geometry"]) if d.get("geometry") else []
                    if not image or not boxes:
                        continue
                    jobs.append((kind, str(f["id"]), str(image), boxes[0]))
                    taken += 1
                    seen_types[kind] += 1
                    if taken >= per_feature:
                        break

        def thumb(image_id: str) -> tuple[str, str | None]:
            try:
                return image_id, graph.get(image_id, fields="thumb_2048_url").get("thumb_2048_url")
            except Exception:
                return image_id, None

        need = sorted({j[2] for j in jobs})
        with ThreadPoolExecutor(workers) as pool:
            urls = {i: u for i, u in pool.map(thumb, need) if u}
        paths = src.fetch_many(sorted(urls), urls=urls)
        n = 0
        for kind, fid, image_id, (x1, y1, x2, y2) in jobs:
            if image_id not in paths:
                continue
            img = cv2.imread(str(paths[image_id]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            box = (x1 * w, y1 * h, x2 * w, y2 * h)
            if min(box[2] - box[0], box[3] - box[1]) < min_side_px:
                continue
            dst = cache / "crops" / split / kind / f"{fid}_{image_id}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), square_crop(img, box), [cv2.IMWRITE_JPEG_QUALITY, 95])
            counts[split][kind] += 1
            n += 1
        tell(f"{name} ({split}): {len(feats)} mapped signs, {n} crops")
    summary = {
        "counts": {s: dict(c) for s, c in counts.items()},
        "licence": LICENCE,
        "attribution": ATTRIBUTION,
    }
    (cache / "crops" / "summary.json").parent.mkdir(parents=True, exist_ok=True)
    (cache / "crops" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def resplit_crops(
    cache: Path, out: Path, ratios: tuple[float, float, float] = AREA_RATIOS
) -> dict[str, dict[str, int]]:
    """Copy the sign-type crops into ``<out>/<split>/<type>/`` with splits by mapped sign (map feature id, the file
    name's prefix) instead of by area: every crop of one physical sign stays in one split, and the splits get the
    intended shares even though a few areas hold most of the mapped signs."""
    import shutil

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for crop in sorted((cache / "crops").glob("*/*/*.jpg")):
        kind = crop.parent.name
        feature = crop.stem.split("_", 1)[0]
        split = split_of(f"mapillary_sign/{feature}", SEED, ratios)
        dst = out / split / kind / crop.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(crop, dst)
        counts[split][kind] += 1
    return {s: dict(c) for s, c in counts.items()}
