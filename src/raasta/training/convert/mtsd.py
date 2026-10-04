"""Mapillary Traffic Sign Dataset (COCO copy) and the Model B dataset builder (PLAN §9.4; task C5).

MTSD is CC BY-NC-SA 4.0 (tier ``poc``): fine for a research PoC, not for commercial use. Layout expected:
``<root>/{train,valid,test}/*.jpg`` with ``<root>/<split>/_annotations.coco.json``. For Model B every MTSD
category, including the generic ``other-sign`` that makes up two thirds of the boxes, is the single class
``traffic_sign``. ``sign_type_of`` maps category names to the IRC sign types of Classifier C (crops, built later);
the rules are by name pattern and provisional: MTSD signs are drawn to the world's conventions, and Indian
signs follow the same shapes and colours but are not identical.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from raasta.core.config import Config, DatasetClassMap
from raasta.training.convert import rdd2022
from raasta.training.convert.common import (
    DEFAULT_RATIOS,
    ImageRecord,
    Manifest,
    _h,
    assign_splits,
    write_yolo_dataset,
)
from raasta.training.convert.generic import read_coco

NAME = "mtsd"
LICENCE = "CC BY-NC-SA 4.0 (non-commercial); Kaggle uploads tag it MIT, which does not override the original terms"
SOURCE = "https://www.mapillary.com/dataset/trafficsign (Ertler et al., LREC 2020)"
SPLIT_FOLDERS = {"train": "train", "valid": "val", "test": "test"}

#: (pattern on the category name, IRC sign type), first match wins. Provisional.
SIGN_TYPE_RULES: tuple[tuple[str, str], ...] = (
    (r"^warning--hairpin-curve", "hairpin"),
    (r"^warning--(double-reverse-curve|double-curve|double-turn)", "reverse_bend"),
    (r"^warning--winding-road", "series_of_bends"),
    (r"^warning--curve-left", "curve_left"),
    (r"^warning--curve-right", "curve_right"),
    (r"^complementary--chevron", "chevron"),
    (r"^warning--(school-zone|children)", "school_ahead"),
    (r"^warning--junction-with-a-side-road", "side_road"),
    (r"^warning--crossroads", "cross_road"),
    (r"^warning--(t-roads|y-roads)", "t_junction"),
    (r"^warning--narrow-bridge", "narrow_bridge"),
    (r"^regulatory--maximum-speed-limit", "speed_limit"),
    (r"^warning--railroad", "level_crossing"),
    (r"^warning--", "other_warning"),
    (r"^regulatory--", "other_regulatory"),
    (r"^information--", "informatory"),
)


def sign_type_of(category: str) -> str | None:
    """IRC sign type of an MTSD category, or ``None`` for ``other-sign`` and other complementary plates."""
    for pattern, kind in SIGN_TYPE_RULES:
        if re.match(pattern, category):
            return kind
    return None


def class_map(categories: Sequence[str]) -> dict[str, DatasetClassMap]:
    return {c: DatasetClassMap(model="B", cls="traffic_sign") for c in categories}


def read_mtsd(
    root: Path, *, max_images: dict[str, int] | None = None, seed: int = 0
) -> tuple[list[ImageRecord], Counter[str]]:
    """Records of the official splits, at most ``max_images[split]`` per split chosen by hash order."""
    import json

    records: list[ImageRecord] = []
    for folder, split in SPLIT_FOLDERS.items():
        ann = root / folder / "_annotations.coco.json"
        if not ann.exists():
            continue
        names = [c["name"] for c in json.loads(ann.read_text(encoding="utf-8"))["categories"]]
        recs, _ = read_coco(ann, root / folder, class_map(names), "B", prefix=NAME, split=split)
        cap = (max_images or {}).get(split)
        if cap is not None and len(recs) > cap:
            recs = sorted(recs, key=lambda r: _h(seed, r.key))[:cap]
        records += recs
    return records, Counter()


def convert_model_b(
    out_dir: Path,
    cfg: Config,
    *,
    mtsd_root: Path | None = None,
    rdd_root: Path | None = None,
    mtsd_max_images: dict[str, int] | None = None,
    seed: int = 0,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    link: bool = False,
    resize_max_side: int | None = 1280,
    created_at: datetime | None = None,
) -> Manifest:
    """One Model B dataset: MTSD signs (official splits) plus RDD2022 faded lines (hash splits)."""
    records: list[ImageRecord] = []
    parts: list[str] = []
    dropped: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    licences: list[str] = []
    if mtsd_root is not None:
        recs, _ = read_mtsd(mtsd_root, max_images=mtsd_max_images, seed=seed)
        records += recs
        parts.append(f"MTSD {len(recs)} images")
        licences.append(f"MTSD: {LICENCE}")
    if rdd_root is not None:
        _, b_recs, dropped, skipped = rdd2022.read_records(rdd_root, cfg)
        b_recs = assign_splits([r for r in b_recs if r.boxes], seed, ratios)
        records += b_recs
        parts.append(f"RDD2022 {len(b_recs)} images")
        licences.append(f"RDD2022: {rdd2022.LICENCE}")
    if not records:
        raise ValueError("give at least one of mtsd_root and rdd_root")
    keys = Counter(r.key for r in records)
    if any(n > 1 for n in keys.values()):
        raise ValueError("image keys collide between the sources")
    return write_yolo_dataset(
        records, cfg.taxonomy.model_b.classes, out_dir, name="model_b_v1", version="1",
        source="; ".join([SOURCE if mtsd_root else "", rdd2022.SOURCE if rdd_root else ""]).strip("; "),
        licence=" | ".join(licences), licence_tier="poc", role="B", seed=seed, ratios=ratios,
        dropped=dropped, skipped=skipped, link=link, resize_max_side=resize_max_side, created_at=created_at,
        notes=[
            "Sources: " + ", ".join(parts) + ". Every MTSD category is the single class traffic_sign.",
            "Model B has no labels yet for crash_barrier and delineator: no public dataset was found; they come from the field set.",
            "MTSD images (about 3264 x 2448 px) are downscaled to at most 1280 px on the long side when written.",
        ],
    )  # fmt: skip
