"""The Model A v3 training data (ADR-022), rebuilt from local copies of RDD2022 and SVRDD.

Exactly what ``notebooks/kaggle/run_model_a_v3.py`` trained Model A v3 on, so a new detector trained on the result
competes on equal terms:

- ``all/model_a``: RDD2022 street-level countries (China_Drone is left out: top-down drone views) with 10% background
  images and hash splits (seed 0), plus SVRDD with its district splits; images downscaled to 1280 px.
- ``india/model_a``: RDD2022 India alone with the same seed. Its test split is the India test split every Model A
  version has been reported on (352 images, 696 boxes), unchanged since v1.

RDD2022 class codes that ``taxonomy.rdd2022`` does not know are dropped and listed in the result, as the Kaggle job
did; they are never mapped to a class silently.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from raasta.core.config import Config, DatasetClassMap
from raasta.training.convert import rdd2022, svrdd
from raasta.training.convert.common import (
    DEFAULT_RATIOS,
    Manifest,
    assign_splits,
    background_subset,
    write_yolo_dataset,
)

STREET_COUNTRIES = ("China_MotorBike", "Czech", "India", "Japan", "Norway", "United_States")
SEED = 0
BACKGROUND_FRACTION = 0.1
RESIZE_MAX_SIDE = 1280


@dataclass
class ModelAData:
    all: Manifest  # training data of Model A v3 (all/model_a)
    india: Manifest  # India-only data whose test split is the reported benchmark (india/model_a)
    rdd_codes: dict[str, int]  # every RDD2022 class code seen, with counts
    unknown_codes: list[str]  # codes outside taxonomy.rdd2022, dropped
    svrdd_dropped: dict[str, int]
    svrdd_skipped: dict[str, int]


def rdd_codes(src: Path, countries: tuple[str, ...] = STREET_COUNTRIES) -> Counter[str]:
    codes: Counter[str] = Counter()
    for c in countries:
        xml_dir = src / c / "train" / "annotations" / "xmls"
        if not xml_dir.is_dir():
            raise rdd2022.ConvertError(f"RDD2022 country {c} not found at {xml_dir}")
        for xml in sorted(xml_dir.glob("*.xml")):
            codes.update(code for code, *_ in rdd2022.parse_voc(xml)[2])
    return codes


def build(rdd_src: Path, svrdd_root: Path, out_dir: Path, cfg: Config) -> ModelAData:
    """Write ``<out_dir>/all/model_a`` and ``<out_dir>/india/model_{a,b}``.

    ``rdd_src`` holds one folder per RDD2022 country; ``svrdd_root`` is the unpacked ``SVRDD_YOLO`` folder. Images are
    copied (never linked), so the result is self-contained.
    """
    codes = rdd_codes(rdd_src)
    unknown = sorted(set(codes) - set(cfg.taxonomy.rdd2022))
    if unknown:  # a copy, so the caller's config is never changed
        cfg = cfg.model_copy(deep=True)
        for code in unknown:
            cfg.taxonomy.rdd2022[code] = DatasetClassMap(model="drop")
    a_recs, _b, dropped, skipped = rdd2022.read_records(rdd_src, cfg, STREET_COUNTRIES)
    a_recs = assign_splits(
        background_subset(a_recs, BACKGROUND_FRACTION, SEED), SEED, DEFAULT_RATIOS
    )
    sv_recs, sv_dropped, sv_skipped = svrdd.read_records(svrdd_root)
    notes = [
        f"Model A v3 data (ADR-022): RDD2022 {', '.join(STREET_COUNTRIES)} with {BACKGROUND_FRACTION:.0%} background "
        f"images and hash splits (seed {SEED}); SVRDD with district splits ({svrdd.HELD_OUT}). Images downscaled "
        f"to {RESIZE_MAX_SIDE} px.",
        f"RDD2022 codes outside taxonomy.rdd2022, dropped: {unknown or 'none'}.",
    ]
    all_manifest = write_yolo_dataset(
        a_recs + sv_recs, cfg.taxonomy.model_a.classes, out_dir / "all" / "model_a",
        name="rdd2022_svrdd_model_a", version="3",
        source=f"RDD2022 (figshare 21431547) + {svrdd.SOURCE}", licence="CC-BY-4.0", licence_tier="production",
        role="A", seed=SEED, dropped=dropped + sv_dropped, skipped=skipped + sv_skipped, link=False,
        resize_max_side=RESIZE_MAX_SIDE, notes=notes,
    )  # fmt: skip
    india = rdd2022.convert(rdd_src, out_dir / "india", cfg, seed=SEED, only=["India"], link=False)
    return ModelAData(
        all=all_manifest,
        india=india["A"],
        rdd_codes=dict(sorted(codes.items())),
        unknown_codes=unknown,
        svrdd_dropped=dict(sv_dropped),
        svrdd_skipped=dict(sv_skipped),
    )
