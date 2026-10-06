"""Converters for the openly downloadable datasets behind the supplementary detectors (ADR-017).

Each supplement learns only the classes its dataset labels everywhere in its images, so no image teaches a
visible object as background:

- ``surface`` (ravelling, patch): Attain, Mendeley ``nykrzdm74f`` (CC BY 4.0), subsets SMP_WS v1 (YOLO boxes) and
  v2 (VOC XML boxes).
- ``delineator``: AHRV, Zenodo 22914618 (CC BY 4.0), official COCO splits.
- ``barrier`` (crash_barrier): the ROD obstacle dataset on Hugging Face (MIT), "Guard rail" only.

Downloads use public, login-free endpoints; the converters work on any local copy laid out the same way.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from raasta.core.config import Config, DatasetClassMap
from raasta.training.convert.common import (
    Box,
    ImageRecord,
    Manifest,
    assign_splits,
    background_subset,
    write_yolo_dataset,
)
from raasta.training.convert.generic import _mapped, read_coco, read_yolo_dataset

#: classes of each supplementary detector (all are Model A or Model B taxonomy classes)
SUPPLEMENT_CLASSES: dict[str, tuple[str, list[str]]] = {
    "surface": ("A", ["ravelling", "patch"]),
    "wear": ("A", ["ravelling", "edge_break"]),
    "delineator": ("B", ["delineator"]),
    "barrier": ("B", ["crash_barrier"]),
}

MENDELEY = "https://data.mendeley.com/public-api/datasets/nykrzdm74f"
#: Attain subset -> (images folder id, labels folder id, label format)
ATTAIN_FOLDERS = {
    "ws_v1": (
        "737a0627-89a0-429e-b9c6-3c73dd85647e",
        "e062757e-7d0e-4f48-a8b8-6451c9455b02",
        "yolo",
    ),
    "ws_v2": (
        "7f0c3a77-ef0e-4677-9fce-65a849ac9f4a",
        "e28a62b7-0f73-43f7-8df6-c86f41ca7a01",
        "voc",
    ),
}
#: class order of the v1 YOLO labels, from ``Attain_SMP_WS_V1.0_data.yaml`` (read 2026-10-05)
ATTAIN_V1_NAMES = [
    "Alligator crack - High", "Alligator crack - Low", "Alligator crack - low", "Block crack - Low",
    "Faded marking - High", "Faded marking - Low", "Linear crack - High", "Linear crack - Low",
    "Manhole - High", "Manhole - Low", "Patch - Low", "Pothole - High", "Pothole - Low", "Raveling - Low",
    "Weathering - High", "Weathering - Low",
]  # fmt: skip
AHRV_URL = "https://zenodo.org/records/22914618/files/ahrv_dataset_v100.zip?download=1"
ROD_REPO = "ty-li/Obstacle-Detection-Dataset-YOLO"


def _class_map(cfg: Config, name: str) -> Mapping[str, DatasetClassMap]:
    entry = cfg.taxonomy.datasets.get(name)
    if entry is None:
        raise KeyError(f"taxonomy.datasets has no entry {name!r}")
    return entry.class_map


# ---- Attain -----------------------------------------------------------------------------------------


def download_attain(dst: Path, get: Callable[[str], bytes], workers: int = 16) -> dict[str, int]:
    """Fetch the two Attain WS subsets into ``dst/<subset>/{images,labels}`` (skips files already there)."""
    counts: dict[str, int] = {}
    for subset, (img_id, lab_id, _) in ATTAIN_FOLDERS.items():
        jobs: list[tuple[str, Path]] = []
        for folder, kind in ((img_id, "images"), (lab_id, "labels")):
            listing = json.loads(get(f"{MENDELEY}/files?folder_id={folder}&version=1"))
            for f in listing:
                jobs.append(
                    (f["content_details"]["download_url"], dst / subset / kind / f["filename"])
                )

        def one(job: tuple[str, Path]) -> None:
            url, path = job
            if path.exists() and path.stat().st_size > 0:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(get(url))

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, jobs))
        counts[subset] = len(jobs)
    return counts


def _voc_boxes(xml_path: Path) -> tuple[int, int, list[tuple[str, float, float, float, float]]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(size.findtext("width", "0")) if size is not None else 0
    h = int(size.findtext("height", "0")) if size is not None else 0
    out = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        out.append((
            (obj.findtext("name") or "").strip(),
            float(bb.findtext("xmin", "0")), float(bb.findtext("ymin", "0")),
            float(bb.findtext("xmax", "0")), float(bb.findtext("ymax", "0")),
        ))  # fmt: skip
    return w, h, out


def read_attain(
    root: Path,
    class_map: Mapping[str, DatasetClassMap],
    *,
    image_size: Callable[[Path], tuple[int, int]] | None = None,
) -> tuple[list[ImageRecord], Counter[str]]:
    """Records of both subsets, boxes mapped to Model A classes (only those the class map keeps)."""
    from raasta.training.convert.generic import _size

    size_of = image_size or _size
    dropped: Counter[str] = Counter()
    records: list[ImageRecord] = []
    for subset, (_, _, fmt) in ATTAIN_FOLDERS.items():
        img_dir, lab_dir = root / subset / "images", root / subset / "labels"
        for img in sorted(
            p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ):
            if fmt == "voc":
                lab = lab_dir / f"{img.stem}.xml"
                w, h, raw = _voc_boxes(lab) if lab.exists() else (0, 0, [])
                if not w or not h:
                    w, h = size_of(img)
            else:
                w, h = size_of(img)
                lab = lab_dir / f"{img.stem}.txt"
                raw = []
                for line in lab.read_text(encoding="utf-8").splitlines() if lab.exists() else []:
                    parts = line.split()
                    if len(parts) == 5:  # a box: centre x, centre y, width, height (normalised)
                        cx, cy, bw, bh = (float(v) for v in parts[1:])
                        raw.append((ATTAIN_V1_NAMES[int(parts[0])], (cx - bw / 2) * w, (cy - bh / 2) * h,
                                    (cx + bw / 2) * w, (cy + bh / 2) * h))  # fmt: skip
                    elif (
                        len(parts) >= 7 and len(parts) % 2 == 1
                    ):  # a polygon: x y pairs; its bounding box
                        xs = [float(v) * w for v in parts[1::2]]
                        ys = [float(v) * h for v in parts[2::2]]
                        raw.append(
                            (ATTAIN_V1_NAMES[int(parts[0])], min(xs), min(ys), max(xs), max(ys))
                        )
                    else:
                        dropped["<malformed line>"] += 1
            rec = ImageRecord(
                f"attain_{subset}_{img.stem}", img, w, h, f"attain/{subset}/{img.stem}", subset
            )
            for name, x1, y1, x2, y2 in raw:
                cls = _mapped(name, class_map, "A", dropped)
                if cls is not None:
                    rec.boxes.append(Box(cls, x1, y1, x2, y2))
            records.append(rec)
    return records, dropped


# ---- writers --------------------------------------------------------------------------------------------


def _write(
    name: str, recs: Sequence[ImageRecord], cfg: Config, dataset: str, out_dir: Path, seed: int,
    dropped: Counter[str], notes: Sequence[str], resize_max_side: int | None = None,
) -> Manifest:  # fmt: skip
    role, classes = SUPPLEMENT_CLASSES[name]
    entry = cfg.taxonomy.datasets[dataset]
    return write_yolo_dataset(
        recs, classes, out_dir, name=f"{dataset}_{name}", version="1", source=entry.source,
        licence=entry.licence, licence_tier=entry.licence_tier, role=role, seed=seed, dropped=dropped,
        link=resize_max_side is None, resize_max_side=resize_max_side, notes=[entry.note, *notes],
    )  # fmt: skip


def image_hash(path: Path) -> str:
    """Difference hash of the image at 9x8 (64 bits): equal for re-encoded or lightly rescaled copies."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"cannot read image {path}")
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def dedupe(
    records: Sequence[ImageRecord], hash_of: Callable[[Path], str] = image_hash
) -> tuple[list[ImageRecord], int]:
    """The same frame in both Attain subsets keeps only the later subset's copy (v2, re-annotated). The hash also
    becomes the split group, so near-identical frames (consecutive dashcam frames) never straddle train and test."""
    newest: dict[str, str] = {}
    for r in records:
        h = hash_of(r.path)
        r.group = f"attain/{h}"
        newest[h] = max(newest.get(h, ""), r.stratum)
    keep = [
        r
        for r in sorted(records, key=lambda r: r.key)
        if r.stratum == newest[r.group.split("/", 1)[1]]
    ]
    return keep, len(records) - len(keep)


def convert_surface(root: Path, out_dir: Path, cfg: Config, seed: int = 0) -> Manifest:
    recs, dropped = read_attain(root, _class_map(cfg, "attain"))
    recs, n_dup = dedupe(recs)
    recs = assign_splits(background_subset(recs, 0.15, seed), seed)
    return _write("surface", recs, cfg, "attain", out_dir, seed, dropped,
                  [f"{n_dup} duplicate frames across the v1 and v2 subsets removed (v2 kept); splits grouped by image hash. "
                   "15% background images."])  # fmt: skip


def convert_wear(root: Path, out_dir: Path, cfg: Config, seed: int = 0) -> Manifest:
    """Ravelling (raveling plus weathering) and edge break (lane/shoulder drop-off) from the same Attain images."""
    recs, dropped = read_attain(root, _class_map(cfg, "attain_wear"))
    recs, n_dup = dedupe(recs)
    recs = assign_splits(background_subset(recs, 0.15, seed), seed)
    return _write("wear", recs, cfg, "attain_wear", out_dir, seed, dropped,
                  [f"{n_dup} duplicate frames across the v1 and v2 subsets removed (v2 kept); splits grouped by image hash. "
                   "15% background images."])  # fmt: skip


def convert_delineator(root: Path, out_dir: Path, cfg: Config, seed: int = 0) -> Manifest:
    """``root`` is the unpacked ``ahrv_dataset_v100`` folder (``<split>/labels.json`` and ``<split>/data/``)."""
    cmap = _class_map(cfg, "ahrv")
    recs: list[ImageRecord] = []
    dropped: Counter[str] = Counter()
    for split in ("train", "val", "test"):
        r, d = read_coco(
            root / split / "labels.json",
            root / split / "data",
            cmap,
            "B",
            prefix=f"ahrv_{split}",
            split=split,
        )
        recs += r
        dropped.update(d)
    recs = background_subset(recs, 0.15, seed)
    return _write("delineator", recs, cfg, "ahrv", out_dir, seed, dropped,
                  ["Official AHRV splits. Frames downscaled to 1920 px. 15% background images."], resize_max_side=1920)  # fmt: skip


def convert_barrier(root: Path, out_dir: Path, cfg: Config, seed: int = 0) -> Manifest:
    """``root`` holds ``data.yaml`` and ``{train,valid,test}/{images,labels}`` (only the files fetched)."""
    recs, dropped = read_yolo_dataset(root, _class_map(cfg, "rod_obstacle"), "B", prefix="rod")
    recs = [r for r in recs if r.path.exists()]
    recs = background_subset(recs, 0.2, seed)
    return _write("barrier", recs, cfg, "rod_obstacle", out_dir, seed, dropped,
                  ["Official ROD splits. Images without a guard rail kept as 20% background."])  # fmt: skip


def rod_files_to_fetch(
    label_texts: Mapping[str, str], guard_rail_id: int, background_every: int = 6
) -> list[str]:
    """Label paths (``train/labels/x.txt``) whose image to fetch: every image with a guard rail, plus every
    ``background_every``-th of the others (sorted, so the choice is stable)."""
    pos, neg = [], []
    for path in sorted(label_texts):
        ids = {int(line.split()[0]) for line in label_texts[path].splitlines() if line.split()}
        (pos if guard_rail_id in ids else neg).append(path)
    return pos + neg[::background_every]
