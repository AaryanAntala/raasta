"""DORIE (Zenodo 17277466, CC BY 4.0) to Model B records: signs, crash barriers and delineators.

Layout: ``<root>/images/{train,val,test}/*.JPG`` and ``<root>/labels/{train,val,test}/*.txt`` (YOLO boxes). The label
files carry class ids only, and the dataset record lists the class names in a different order from the ids, so the id
order below was read from the data (box shapes and counts, then checked on image crops) and is the only source of
names here. The class map is ``taxonomy.datasets.dorie``.

``convert`` writes one YOLO dataset for a chosen set of Model B classes (for example ``["crash_barrier"]`` for the
barrier detector) with the official splits; frames are downscaled to 1920 px (the originals are 5568 x 4872).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from raasta.core.config import Config
from raasta.training.convert.common import Box, ImageRecord, Manifest, write_yolo_dataset
from raasta.training.convert.generic import _mapped, _size

NAME = "dorie"
#: class id -> name, in id order (read from the data, 2026-10-21)
CLASS_NAMES = [
    "bollard", "delineator", "prohibitory_sign", "danger_sign", "mandatory_sign", "other_sign",
    "car", "truck", "guardrail", "road",
]  # fmt: skip
SPLITS = ("train", "val", "test")
RESIZE_MAX_SIDE = 1920


class DorieError(ValueError):
    """The DORIE folder or a label file does not look as expected."""


def read_records(
    root: Path, cfg: Config, image_size: Callable[[Path], tuple[int, int]] | None = None
) -> tuple[list[ImageRecord], Counter[str]]:
    """Every image with its Model B boxes and official split, and the counts of dropped classes."""
    cmap = cfg.taxonomy.datasets[NAME].class_map
    if set(cmap) != set(CLASS_NAMES):
        raise DorieError(f"taxonomy.datasets.dorie must map exactly {CLASS_NAMES}")
    size_of = image_size or _size
    records: list[ImageRecord] = []
    dropped: Counter[str] = Counter()
    for split in SPLITS:
        img_dir = root / "images" / split
        if not img_dir.is_dir():
            raise DorieError(f"no folder {img_dir}")
        for img in sorted(
            p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ):
            label = root / "labels" / split / f"{img.stem}.txt"
            if not label.exists():
                raise DorieError(f"label file missing for {img.name}")
            w, h = size_of(img)
            rec = ImageRecord(
                f"{NAME}_{split}_{img.stem}", img, w, h, f"{NAME}/{img.stem}", NAME, split=split
            )
            for line in label.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if not p:
                    continue
                if len(p) != 5:
                    raise DorieError(f"{label}: expected 5 values per line, got {line!r}")
                cid = int(p[0])
                if not 0 <= cid < len(CLASS_NAMES):
                    raise DorieError(f"{label}: class id {cid} outside 0..{len(CLASS_NAMES) - 1}")
                cls = _mapped(CLASS_NAMES[cid], cmap, "B", dropped)
                if cls is None:
                    continue
                cx, cy, bw, bh = (float(v) for v in p[1:])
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


def only(records: Sequence[ImageRecord], classes: Sequence[str]) -> list[ImageRecord]:
    """Copies of the records keeping only boxes of ``classes`` (images left without boxes stay as background)."""
    keep = set(classes)
    return [
        ImageRecord(
            r.key,
            r.path,
            r.width,
            r.height,
            r.group,
            r.stratum,
            [b for b in r.boxes if b.name in keep],
            r.split,
        )
        for r in records
    ]


def convert(
    root: Path, out_dir: Path, cfg: Config, classes: Sequence[str], *, seed: int = 0
) -> Manifest:
    """One YOLO dataset of ``classes`` (Model B classes) with the official splits."""
    unknown = set(classes) - set(cfg.taxonomy.model_b.classes)
    if unknown:
        raise DorieError(f"{sorted(unknown)} are not Model B classes")
    recs, dropped = read_records(root, cfg)
    entry = cfg.taxonomy.datasets[NAME]
    return write_yolo_dataset(
        only(recs, classes), list(classes), out_dir, name=f"{NAME}_{'_'.join(classes)}", version="1",
        source=entry.source, licence=entry.licence, licence_tier=entry.licence_tier, role="B", seed=seed,
        dropped=dropped, link=False, resize_max_side=RESIZE_MAX_SIDE,
        notes=[entry.note, f"Official splits; frames downscaled to {RESIZE_MAX_SIDE} px; all images kept."],
    )  # fmt: skip
