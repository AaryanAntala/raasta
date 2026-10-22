"""SVRDD (Zenodo 10100129, CC BY 4.0) to Model A records (ADR-022).

Baidu street-view frames of five Beijing districts, YOLO text labels. Layout: ``<root>/<District>/images/*.jpg`` and
``<root>/<District>/labels/*.txt``. Class ids: 0 longitudinal crack, 1 transverse crack, 2 alligator crack, 3 pothole,
4 manhole cover (dropped), 5 and 6 longitudinal and transverse patch (both ``patch``). Splits are by district: Fengtai
is validation, Dongcheng is test, the rest train, so no street appears in two splits.

This is the exact reading Model A v3 was trained with (``notebooks/kaggle/run_model_a_v3.py``), kept here so every
later detector trains and is tested on the same records.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path

from raasta.training.convert.common import Box, ImageRecord

NAME = "svrdd"
SOURCE = "SVRDD, Zenodo record 10100129 (Ren et al. 2024)"
LICENCE = "CC-BY-4.0"
#: SVRDD class id -> Model A class
CLASS_MAP = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
    5: "patch",
    6: "patch",
}
DROPPED = {4: "manhole_cover"}
HELD_OUT = {"Fengtai": "val", "Dongcheng": "test"}


class SvrddError(ValueError):
    """The SVRDD folder does not look as expected."""


def _size(path: Path) -> tuple[int, int] | None:
    import cv2

    img = cv2.imread(str(path))
    return None if img is None else (int(img.shape[1]), int(img.shape[0]))


def read_records(
    root: Path, image_size: Callable[[Path], tuple[int, int] | None] | None = None
) -> tuple[list[ImageRecord], Counter[str], Counter[str]]:
    """Records of every district with their district split, dropped-class counts and skipped images.

    ``root`` is the unpacked ``SVRDD_YOLO`` folder. Unreadable images are skipped and counted, as are label lines
    that are not five numbers or carry a class id outside the published list.
    """
    size_of = image_size or _size
    districts = sorted(p for p in root.iterdir() if (p / "images").is_dir())
    if not districts:
        raise SvrddError(f"no <district>/images folders under {root}")
    records: list[ImageRecord] = []
    dropped: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    for district in districts:
        split = HELD_OUT.get(district.name, "train")
        for img in sorted((district / "images").glob("*.jpg")):
            wh = size_of(img)
            if wh is None:
                skipped["unreadable image"] += 1
                continue
            w, h = wh
            boxes = []
            lab = district / "labels" / f"{img.stem}.txt"
            for line in lab.read_text(encoding="utf-8").splitlines() if lab.exists() else []:
                p = line.split()
                if not p:
                    continue
                if len(p) != 5:
                    skipped["malformed label line"] += 1
                    continue
                cid = int(p[0])
                if cid in DROPPED:
                    dropped[DROPPED[cid]] += 1
                    continue
                if cid not in CLASS_MAP:
                    raise SvrddError(f"{lab}: class id {cid} is not in the published SVRDD list")
                cx, cy, bw, bh = (float(v) for v in p[1:])
                boxes.append(
                    Box(
                        CLASS_MAP[cid],
                        (cx - bw / 2) * w,
                        (cy - bh / 2) * h,
                        (cx + bw / 2) * w,
                        (cy + bh / 2) * h,
                    )
                )
            records.append(
                ImageRecord(
                    f"svrdd_{district.name}_{img.stem}",
                    img,
                    w,
                    h,
                    district.name,
                    NAME,
                    boxes,
                    split,
                )
            )
    return records, dropped, skipped
