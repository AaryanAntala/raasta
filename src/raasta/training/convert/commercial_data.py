"""Training data of the commercial detectors (commercial rebuild plan): every source is licensed for commercial use.

Each detector gets its own single-class YOLO dataset under ``<out>/<name>``:

- ``markings``: RDD2022 faded lines (D44) from the street-level countries (China_Drone is left out, as for Model A),
  with 10% background images (RDD images without a faded line: intact markings and plain road) and hash splits
  (seed 0). The splits are per image key, so India's test images are exactly Model B v1's marking test split
  (83 images, 104 boxes).
- ``markings_india``: India alone, every test image including all backgrounds: the marking contest set, which also
  measures false alarms on intact markings.
- ``delineator``: AHRV road delineators and DORIE delineators, official splits, 15% background images.
- ``signs``: DORIE's four sign classes as ``traffic_sign``, official splits, every image.
- ``barrier``: DORIE guardrails as ``crash_barrier``, official splits, every image.

Licences: RDD2022, AHRV and DORIE are CC BY 4.0 (attribution in docs/licences.md). RDD2022 class codes that
``taxonomy.rdd2022`` does not know are dropped and listed, as for Model A.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from raasta.core.config import Config, DatasetClassMap
from raasta.training.convert import dorie, rdd2022
from raasta.training.convert.common import (
    DEFAULT_RATIOS,
    ImageRecord,
    Manifest,
    assign_splits,
    background_subset,
    write_yolo_dataset,
)
from raasta.training.convert.generic import read_coco
from raasta.training.convert.model_a_data import STREET_COUNTRIES, rdd_codes

SEED = 0
RDD_RESIZE = 1280
DORIE_AHRV_RESIZE = 1920
MARKINGS_BACKGROUND = 0.1
DELINEATOR_BACKGROUND = 0.15
DATASETS = ("markings", "markings_india", "delineator", "signs", "barrier")


def _rdd_cfg(rdd_src: Path, cfg: Config) -> tuple[Config, list[str]]:
    unknown = sorted(set(rdd_codes(rdd_src)) - set(cfg.taxonomy.rdd2022))
    if unknown:  # a copy, so the caller's config is never changed
        cfg = cfg.model_copy(deep=True)
        for code in unknown:
            cfg.taxonomy.rdd2022[code] = DatasetClassMap(model="drop")
    return cfg, unknown


def marking_records(
    rdd_src: Path, cfg: Config
) -> tuple[list[ImageRecord], Counter[str], list[str]]:
    """Every street-level RDD2022 image with its faded-line boxes and hash split (no background chosen yet)."""
    cfg, unknown = _rdd_cfg(rdd_src, cfg)
    _a, b_recs, dropped, _skipped = rdd2022.read_records(rdd_src, cfg, STREET_COUNTRIES)
    return assign_splits(b_recs, SEED, DEFAULT_RATIOS), dropped, unknown


def build_markings(rdd_src: Path, out: Path, cfg: Config) -> dict[str, Manifest]:
    recs, dropped, unknown = marking_records(rdd_src, cfg)
    rdd_entry: dict[str, Any] = dict(source=rdd2022.SOURCE, licence="CC-BY-4.0", licence_tier="production", role="B", seed=SEED,
                     dropped=dropped, link=False, resize_max_side=RDD_RESIZE)  # fmt: skip
    codes = f"RDD2022 codes outside taxonomy.rdd2022, dropped: {unknown or 'none'}."
    train = write_yolo_dataset(
        background_subset(recs, MARKINGS_BACKGROUND, SEED), ["marking_faded"], out / "markings",
        name="rdd2022_markings", version="1", notes=[
            f"RDD2022 D44 (faded line) from {', '.join(STREET_COUNTRIES)}; {MARKINGS_BACKGROUND:.0%} background "
            f"images; hash splits (seed {SEED}); downscaled to {RDD_RESIZE} px.", codes,
        ], **rdd_entry,
    )  # fmt: skip
    india = [r for r in recs if r.stratum == "India" and r.split == "test"]
    test = write_yolo_dataset(
        india, ["marking_faded"], out / "markings_india", name="rdd2022_india_markings_test", version="1",
        notes=["RDD2022 India test split with every background image: the faded-marking contest set.", codes],
        **rdd_entry,
    )  # fmt: skip
    return {"markings": train, "markings_india": test}


def build_delineator(ahrv_root: Path, dorie_root: Path, out: Path, cfg: Config) -> Manifest:
    recs: list[ImageRecord] = []
    dropped: Counter[str] = Counter()
    cmap = cfg.taxonomy.datasets["ahrv"].class_map
    for split in ("train", "val", "test"):
        r, d = read_coco(ahrv_root / split / "labels.json", ahrv_root / split / "data", cmap, "B",
                         prefix=f"ahrv_{split}", split=split)  # fmt: skip
        recs += r
        dropped.update(d)
    d_recs, d_dropped = dorie.read_records(dorie_root, cfg)
    recs += dorie.only(d_recs, ["delineator"])
    dropped.update(d_dropped)
    return write_yolo_dataset(
        background_subset(recs, DELINEATOR_BACKGROUND, SEED), ["delineator"], out / "delineator",
        name="ahrv_dorie_delineator", version="1",
        source=f"{cfg.taxonomy.datasets['ahrv'].source}; {cfg.taxonomy.datasets['dorie'].source}",
        licence="CC-BY-4.0", licence_tier="production", role="B", seed=SEED, dropped=dropped, link=False,
        resize_max_side=DORIE_AHRV_RESIZE,
        notes=[f"AHRV and DORIE official splits; {DELINEATOR_BACKGROUND:.0%} background images; downscaled to "
               f"{DORIE_AHRV_RESIZE} px."],
    )  # fmt: skip


def build_dorie(dorie_root: Path, out: Path, cfg: Config, name: str, cls: str) -> Manifest:
    return dorie.convert(dorie_root, out / name, cfg, [cls], seed=SEED)


def build(
    rdd_src: Path,
    ahrv_root: Path,
    dorie_root: Path,
    out: Path,
    cfg: Config,
    only: tuple[str, ...] = DATASETS,
) -> dict[str, Manifest]:
    """Write the datasets named in ``only`` (all by default)."""
    unknown = set(only) - set(DATASETS)
    if unknown:
        raise ValueError(f"unknown datasets {sorted(unknown)}; choose from {DATASETS}")
    done: dict[str, Manifest] = {}
    if {"markings", "markings_india"} & set(only):
        done.update(build_markings(rdd_src, out, cfg))
    if "delineator" in only:
        done["delineator"] = build_delineator(ahrv_root, dorie_root, out, cfg)
    if "signs" in only:
        done["signs"] = build_dorie(dorie_root, out, cfg, "signs", "traffic_sign")
    if "barrier" in only:
        done["barrier"] = build_dorie(dorie_root, out, cfg, "barrier", "crash_barrier")
    return done
