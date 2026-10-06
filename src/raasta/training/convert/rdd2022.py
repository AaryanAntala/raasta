"""RDD2022 (PASCAL VOC XML, one folder per country) to YOLO datasets for Models A and B (PLAN §9.1).

Expected layout: ``<src>/<Country>/train/images/*.jpg`` and ``<src>/<Country>/train/annotations/xmls/*.xml``
(the official test images carry no public labels and are ignored). The class map is
``taxonomy.rdd2022``: D00, D10, D20 and D40 feed Model A, D44 (faded line) feeds Model B, D43, D50 and
the construction-joint codes are dropped and counted. Images that end up with no box for a model are
background images for it; only ``background_fraction`` of them is kept for Model A.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from raasta.core.config import Config
from raasta.training.convert.common import (
    DEFAULT_RATIOS,
    Box,
    ImageRecord,
    Manifest,
    assign_splits,
    background_subset,
    write_yolo_dataset,
)

NAME = "rdd2022"
LICENCE = "CC BY 4.0 per the dataset authors (to re-check on the dataset page; some mirrors list other terms)"
SOURCE = "https://github.com/sekilab/RoadDamageDetector (Arya et al., CRDDC 2022)"


class ConvertError(ValueError):
    """The source data does not look as expected, or a class is not in the class map."""


def parse_voc(xml_path: Path) -> tuple[int, int, list[tuple[str, float, float, float, float]]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ConvertError(f"{xml_path.name}: no <size>")
    w, h = int(float(size.findtext("width", "0"))), int(float(size.findtext("height", "0")))
    if w <= 0 or h <= 0:
        raise ConvertError(f"{xml_path.name}: bad image size {w}x{h}")
    objs = []
    for o in root.findall("object"):
        bb = o.find("bndbox")
        if bb is None:
            continue
        objs.append(
            (
                (o.findtext("name") or "").strip(),
                *(float(bb.findtext(k, "nan")) for k in ("xmin", "ymin", "xmax", "ymax")),
            )
        )
    return w, h, objs


def countries(src: Path) -> list[Path]:
    found = sorted(
        p.parent.parent.parent for p in src.glob("*/train/annotations/xmls") if p.is_dir()
    )
    if not found:
        raise ConvertError(f"no <country>/train/annotations/xmls folders under {src}")
    return found


def read_records(
    src: Path, cfg: Config, only: Sequence[str] = ()
) -> tuple[list[ImageRecord], list[ImageRecord], Counter[str], Counter[str]]:
    """Records for Model A and Model B (same images, different boxes), dropped-class counts, skips."""
    cmap = cfg.taxonomy.rdd2022
    a_recs: list[ImageRecord] = []
    b_recs: list[ImageRecord] = []
    dropped: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    for cdir in countries(src):
        if only and cdir.name not in only:
            continue
        for xml in sorted((cdir / "train" / "annotations" / "xmls").glob("*.xml")):
            img = cdir / "train" / "images" / f"{xml.stem}.jpg"
            if not img.exists():
                skipped["image file missing"] += 1
                continue
            w, h, objs = parse_voc(xml)
            a = ImageRecord(
                f"{cdir.name}_{xml.stem}", img, w, h, f"{cdir.name}/{xml.stem}", cdir.name
            )
            b = ImageRecord(a.key, img, w, h, a.group, cdir.name)
            for code, x1, y1, x2, y2 in objs:
                m = cmap.get(code)
                if m is None:
                    raise ConvertError(f"{xml.name}: class {code!r} is not in taxonomy.rdd2022")
                if m.model == "drop":
                    dropped[code] += 1
                elif m.model == "A":
                    a.boxes.append(Box(str(m.cls), x1, y1, x2, y2))
                else:
                    b.boxes.append(Box(str(m.cls), x1, y1, x2, y2))
            a_recs.append(a)
            b_recs.append(b)
    return a_recs, b_recs, dropped, skipped


def convert(
    src: Path,
    out_dir: Path,
    cfg: Config,
    *,
    seed: int = 0,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    background_fraction: float = 0.1,
    only: Sequence[str] = (),
    link: bool = True,
    created_at: datetime | None = None,
    resize_max_side: int | None = None,
) -> dict[str, Manifest]:
    """Write ``<out_dir>/model_a`` and ``<out_dir>/model_b``; returns their manifests."""
    a_recs, b_recs, dropped, skipped = read_records(src, cfg, only)
    a_recs = background_subset(a_recs, background_fraction, seed)
    b_recs = [r for r in b_recs if r.boxes]  # Model B learns from images that show the object
    a_recs, b_recs = assign_splits(a_recs, seed, ratios), assign_splits(b_recs, seed, ratios)
    entry_note = (
        f"Class map taxonomy.rdd2022. Background images kept for Model A: {background_fraction:.0%} of the set. "
        "Splits are by image (RDD has no sequence ids, so near-duplicate frames can fall in different splits)."
    )
    out: dict[str, Manifest] = {}
    for role, recs, classes in (
        ("A", a_recs, cfg.taxonomy.model_a.classes),
        ("B", b_recs, cfg.taxonomy.model_b.classes),
    ):
        out[role] = write_yolo_dataset(
            recs, classes, out_dir / f"model_{role.lower()}",
            name=f"{NAME}{'_' + '_'.join(only).lower() if only else ''}_model_{role.lower()}", version="2022",
            source=SOURCE, licence=LICENCE, licence_tier="poc", role=role, seed=seed, ratios=ratios,
            dropped=dropped, skipped=skipped, link=link, notes=[entry_note], created_at=created_at,
            resize_max_side=resize_max_side,
        )  # fmt: skip
    return out
