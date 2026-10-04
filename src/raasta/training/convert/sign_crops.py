"""Sign-type crops from MTSD for Classifier C (PLAN §4.1, §9.5; task C6).

Each MTSD box whose category maps to an IRC sign type (``mtsd.sign_type_of``; generic ``other-sign`` and plates are
left out) becomes a square crop (``models.crops.square_crop``, the same function the GPU job uses). Images are
decoded at half size, which puts MTSD's 3,264 px photos close to the corridor's 1,920 px frames; boxes under 32 px
(full size) are skipped. Splits: MTSD's train images give ``train`` and ``val`` (by image hash); MTSD's validation
images give ``test``, which no training step sees (MTSD's own test labels are not public). Large classes are capped in
``train``; rare classes are repeated in ``train`` up to ``min_train`` files (oversampling; the copies are augmented
differently at training time). Folder layout: ``<out>/<split>/<sign type>/<file>.jpg`` (an ImageFolder).
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from raasta.models.crops import square_crop
from raasta.training.convert.common import _h, split_of
from raasta.training.convert.mtsd import LICENCE, SOURCE, sign_type_of

MIN_SIDE_PX = 32  # in the original image
DECODE_SCALE = 2  # decode at half size


@dataclass(frozen=True)
class CropItem:
    image: Path
    ann_id: int
    label: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in the original image
    split: str


def plan_items(
    root: Path, seed: int, cap_train: int, cap_val: int, val_share: float = 0.1
) -> list[CropItem]:
    """Which boxes become crops, with their label and split (no pixels read)."""
    items: list[CropItem] = []
    for folder, kind in (("train", "trainval"), ("valid", "test")):
        ann = root / folder / "_annotations.coco.json"
        doc = json.loads(ann.read_text(encoding="utf-8"))
        cat = {c["id"]: c["name"] for c in doc["categories"]}
        img = {i["id"]: i["file_name"] for i in doc["images"]}
        for a in doc["annotations"]:
            label = sign_type_of(cat[a["category_id"]])
            x, y, w, h = a["bbox"]
            if label is None or min(w, h) < MIN_SIDE_PX:
                continue
            name = img[a["image_id"]]
            split = (
                "test"
                if kind == "test"
                else split_of(f"mtsd/{name}", seed, (1.0 - val_share, val_share, 0.0))
            )
            items.append(
                CropItem(root / folder / name, int(a["id"]), label, (x, y, x + w, y + h), split)
            )
    keep: list[CropItem] = []
    for split, cap in (("train", cap_train), ("val", cap_val), ("test", None)):
        by_label: dict[str, list[CropItem]] = defaultdict(list)
        for it in items:
            if it.split == split:
                by_label[it.label].append(it)
        for _label, group in sorted(by_label.items()):
            group.sort(key=lambda it: _h(seed, f"{it.image.name}/{it.ann_id}"))
            keep += group if cap is None else group[:cap]
    return keep


@dataclass
class CropManifest:
    name: str
    source: str
    licence: str
    licence_tier: str
    seed: int
    crop_px: int
    counts: dict[str, dict[str, int]]  # split -> label -> crops written (before oversampling)
    oversampled: dict[str, int]  # label -> extra copies added to train
    unreadable_images: int


def write_crops(
    items: list[CropItem], out: Path, seed: int, min_train: int = 400, workers: int = 8
) -> CropManifest:
    import cv2

    by_image: dict[Path, list[CropItem]] = defaultdict(list)
    for it in items:
        by_image[it.image].append(it)
    bad = 0

    def one(path: Path) -> list[tuple[CropItem, Path]]:
        img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
        if img is None:
            return []
        done = []
        for it in by_image[path]:
            box = tuple(v / DECODE_SCALE for v in it.box)
            dst = out / it.split / it.label / f"{path.stem}_{it.ann_id}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), square_crop(img, box), [cv2.IMWRITE_JPEG_QUALITY, 95])  # type: ignore[arg-type]
            done.append((it, dst))
        return done

    written: list[tuple[CropItem, Path]] = []
    with ThreadPoolExecutor(workers) as pool:
        for k, res in enumerate(pool.map(one, sorted(by_image))):
            bad += 0 if res else 1
            written += res
            if k % 2000 == 0:
                print(f"crops: {k} of {len(by_image)} images", flush=True)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for it, _ in written:
        counts[it.split][it.label] += 1
    extra: dict[str, int] = {}
    train_files: dict[str, list[Path]] = defaultdict(list)
    for it, p in written:
        if it.split == "train":
            train_files[it.label].append(p)
    for label, files in sorted(train_files.items()):
        files.sort()
        k = 0
        while len(files) + k < min_train:
            src = files[k % len(files)]
            shutil.copy2(src, src.with_name(f"{src.stem}_dup{k}.jpg"))
            k += 1
        if k:
            extra[label] = k
    manifest = CropManifest(
        name="mtsd_sign_types", source=SOURCE, licence=LICENCE, licence_tier="poc", seed=seed, crop_px=128,
        counts={s: dict(c) for s, c in counts.items()}, oversampled=extra, unreadable_images=bad,
    )  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(asdict(manifest), indent=2, sort_keys=True))
    return manifest


def build(
    root: Path,
    out: Path,
    seed: int = 0,
    cap_train: int = 2500,
    cap_val: int = 300,
    min_train: int = 400,
) -> CropManifest:
    return write_crops(plan_items(root, seed, cap_train, cap_val), out, seed, min_train)
