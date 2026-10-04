"""Converters for datasets that already come as YOLO text files or COCO JSON (Roboflow exports, others).

Each takes an explicit ``class_map`` from the dataset's class names to the taxonomy of one model (the
``datasets`` entries of ``configs/taxonomy.yaml``): a class name is mapped, dropped, or, if it is not in the
map at all, raises an error so that a new class is never silently ignored.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from raasta.core.config import DatasetClassMap
from raasta.training.convert.common import Box, ImageRecord

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
YOLO_SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


class ClassMapError(ValueError):
    pass


def _mapped(
    name: str, class_map: Mapping[str, DatasetClassMap], role: str, dropped: Counter[str]
) -> str | None:
    m = class_map.get(name)
    if m is None:
        raise ClassMapError(
            f"class {name!r} is not in the class map; add it as a mapping or as 'drop'"
        )
    if m.model == "drop" or m.model != role:
        dropped[name] += 1
        return None
    assert m.cls is not None
    return m.cls


def read_yolo_dataset(
    root: Path,
    class_map: Mapping[str, DatasetClassMap],
    role: str,
    *,
    prefix: str,
    keep_splits: bool = True,
    image_size: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[list[ImageRecord], Counter[str]]:
    """Read ``<root>/{train,valid,test}/{images,labels}`` and the class names from ``data.yaml``.

    Image sizes are read with OpenCV unless ``image_size`` gives them (tests).
    """
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    dropped: Counter[str] = Counter()
    records: list[ImageRecord] = []
    for folder, split in YOLO_SPLITS.items():
        img_dir = root / folder / "images"
        if not img_dir.is_dir():
            continue
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            w, h = (image_size or {}).get(img.name) or _size(img)
            rec = ImageRecord(
                f"{prefix}_{img.stem}",
                img,
                w,
                h,
                f"{prefix}/{img.stem}",
                prefix,
                split=split if keep_splits else None,
            )
            label = root / folder / "labels" / f"{img.stem}.txt"
            for line in label.read_text(encoding="utf-8").splitlines() if label.exists() else []:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = _mapped(names[int(parts[0])], class_map, role, dropped)
                if cls is None:
                    continue
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                rec.boxes.append(
                    Box(
                        cls,
                        (cx - bw / 2) * w,
                        (cy - bh / 2) * h,
                        (cx + bw / 2) * w,
                        (cy + bh / 2) * h,
                    )
                )
            records.append(rec)
    return records, dropped


def read_coco(
    json_path: Path,
    images_dir: Path,
    class_map: Mapping[str, DatasetClassMap],
    role: str,
    *,
    prefix: str,
    split: str | None = None,
) -> tuple[list[ImageRecord], Counter[str]]:
    """Read one COCO annotation file (boxes as ``[x, y, width, height]`` in pixels)."""
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in doc["categories"]}
    dropped: Counter[str] = Counter()
    by_img: dict[int, ImageRecord] = {}
    for im in doc["images"]:
        stem = Path(im["file_name"]).stem
        by_img[im["id"]] = ImageRecord(
            f"{prefix}_{stem}", images_dir / im["file_name"], int(im["width"]), int(im["height"]),
            f"{prefix}/{stem}", prefix, split=split,
        )  # fmt: skip
    for a in doc["annotations"]:
        cls = _mapped(cat[a["category_id"]], class_map, role, dropped)
        if cls is None or a["image_id"] not in by_img:
            continue
        x, y, w, h = a["bbox"]
        by_img[a["image_id"]].boxes.append(Box(cls, x, y, x + w, y + h))
    return list(by_img.values()), dropped


def _size(path: Path) -> tuple[int, int]:
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise OSError(f"cannot read image {path}")
    return int(img.shape[1]), int(img.shape[0])


def merge_dropped(*counters: Counter[str]) -> Counter[str]:
    total: Counter[str] = Counter()
    for c in counters:
        total.update(c)
    return total


__all__: Sequence[str] = ["ClassMapError", "merge_dropped", "read_coco", "read_yolo_dataset"]
