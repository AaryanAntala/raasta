"""Shared converter machinery: image records, deterministic splits, the YOLO writer and manifests.

Splits are decided by hashing ``seed:group`` so they do not depend on file order, the same image
never lands in two splits, and a group (an image, or a whole sequence/location) stays together.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = (0.8, 0.1, 0.1)
CONVERTER_VERSION = "1"


@dataclass(frozen=True)
class Box:
    name: str  # class name in the target taxonomy
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class ImageRecord:
    key: str  # unique id inside the dataset, used as the file stem
    path: Path
    width: int
    height: int
    group: str  # items with the same group always share a split
    stratum: str = ""  # reported per stratum in the manifest (for example the country)
    boxes: list[Box] = field(default_factory=list)
    split: str | None = None  # set by an official split, else assigned by ``assign_splits``


def split_of(group: str, seed: int, ratios: Sequence[float] = DEFAULT_RATIOS) -> str:
    """The split (train/val/test) of a group: stable under reordering and under adding other groups."""
    if abs(sum(ratios) - 1.0) > 1e-9 or len(ratios) != len(SPLITS):
        raise ValueError("ratios must have three values summing to 1")
    u = int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8], "big") / 2**64
    edge = 0.0
    for name, r in zip(SPLITS, ratios, strict=True):
        edge += r
        if u < edge:
            return name
    return SPLITS[-1]


def assign_splits(
    records: Iterable[ImageRecord], seed: int, ratios: Sequence[float] = DEFAULT_RATIOS
) -> list[ImageRecord]:
    out = list(records)
    for r in out:
        r.split = r.split or split_of(r.group, seed, ratios)
    return out


def clip_box(b: Box, width: int, height: int, min_side_px: float = 2.0) -> Box | None:
    """The box clipped to the image, or ``None`` if nothing usable is left."""
    x1, x2 = sorted((min(max(b.x1, 0.0), width), min(max(b.x2, 0.0), width)))
    y1, y2 = sorted((min(max(b.y1, 0.0), height), min(max(b.y2, 0.0), height)))
    if x2 - x1 < min_side_px or y2 - y1 < min_side_px:
        return None
    return Box(b.name, x1, y1, x2, y2)


def yolo_line(b: Box, class_id: int, width: int, height: int) -> str:
    cx, cy = (b.x1 + b.x2) / 2 / width, (b.y1 + b.y2) / 2 / height
    w, h = (b.x2 - b.x1) / width, (b.y2 - b.y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _place(src: Path, dst: Path, link: bool) -> None:
    """Copy ``src`` to ``dst``, or with ``link`` share its bytes: a symbolic link, or on Windows a hard link (a
    symbolic link there needs administrator rights or developer mode; a hard link needs neither, but both files must
    be on the same volume)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if not link:
        shutil.copy2(src, dst)
    elif os.name == "nt":
        os.link(src.resolve(), dst)
    else:
        os.symlink(src.resolve(), dst)


def _write_resized(src: Path, dst: Path, max_side: int) -> None:
    """Write ``src`` to ``dst`` with its longer side at most ``max_side`` pixels (JPEG quality 92)."""
    import cv2

    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read image {src}")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Manifest:
    name: str
    version: str
    source: str
    licence: str
    licence_tier: str
    seed: int
    ratios: list[float]
    classes: list[str]
    role: str  # which model the labels are for (A or B)
    n_images: dict[str, int]
    n_background: dict[str, int]  # images without any box
    boxes_per_class: dict[str, dict[str, int]]  # split -> class -> count
    images_per_stratum: dict[str, dict[str, int]]  # split -> stratum -> count
    dropped_classes: dict[str, int]  # source classes that were not converted, with counts
    skipped_images: dict[str, int]  # reason -> count
    degenerate_boxes: int
    content_sha256: str  # over file names and label text, so any change shows
    converter_version: str = CONVERTER_VERSION
    created_at: str = ""
    notes: list[str] = field(default_factory=list)


def write_yolo_dataset(
    records: Sequence[ImageRecord],
    classes: Sequence[str],
    out_dir: Path,
    *,
    name: str,
    version: str,
    source: str,
    licence: str,
    licence_tier: str,
    role: str,
    seed: int,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    dropped: Counter[str] | None = None,
    skipped: Counter[str] | None = None,
    link: bool = True,
    resize_max_side: int | None = None,
    notes: Sequence[str] = (),
    created_at: datetime | None = None,
) -> Manifest:
    """Write ``images/<split>``, ``labels/<split>``, ``data.yaml`` and ``manifest.json``."""
    for split in SPLITS:  # data.yaml names all three, even when a split ends up empty
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    ids = {c: i for i, c in enumerate(classes)}
    n_img: Counter[str] = Counter()
    n_bg: Counter[str] = Counter()
    boxes: dict[str, Counter[str]] = defaultdict(Counter)
    strata: dict[str, Counter[str]] = defaultdict(Counter)
    degenerate = 0
    digest = hashlib.sha256()
    seen: set[str] = set()
    for r in sorted(records, key=lambda r: r.key):
        if r.split not in SPLITS:
            raise ValueError(f"{r.key}: split {r.split!r} is not one of {SPLITS}")
        if r.key in seen:
            raise ValueError(f"duplicate image key {r.key!r}")
        seen.add(r.key)
        lines = []
        for b in r.boxes:
            if b.name not in ids:
                raise ValueError(f"{r.key}: class {b.name!r} is not in {list(classes)}")
            clipped = clip_box(b, r.width, r.height)
            if clipped is None:
                degenerate += 1
                continue
            lines.append(yolo_line(clipped, ids[b.name], r.width, r.height))
            boxes[r.split][b.name] += 1
        suffix = r.path.suffix.lower()
        target = out_dir / "images" / r.split / f"{r.key}{suffix}"
        if resize_max_side and max(r.width, r.height) > resize_max_side:
            _write_resized(
                r.path, target, resize_max_side
            )  # labels are normalised, so they stay valid
        else:
            _place(r.path, target, link)
        label = out_dir / "labels" / r.split / f"{r.key}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(lines) + ("\n" if lines else "")
        label.write_text(text, encoding="utf-8")
        digest.update(f"{r.split}/{r.key}{suffix}\n{text}".encode())
        n_img[r.split] += 1
        n_bg[r.split] += 0 if lines else 1
        strata[r.split][r.stratum or "-"] += 1
    (out_dir / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\n"  # no `path`: Ultralytics then uses this file's folder\n
        f"nc: {len(classes)}\nnames: {json.dumps(list(classes))}\n",
        encoding="utf-8",
    )
    manifest = Manifest(
        name=name, version=version, source=source, licence=licence, licence_tier=licence_tier,
        seed=seed, ratios=list(ratios), classes=list(classes), role=role,
        n_images=dict(n_img), n_background=dict(n_bg),
        boxes_per_class={s: dict(c) for s, c in boxes.items()},
        images_per_stratum={s: dict(c) for s, c in strata.items()},
        dropped_classes=dict(dropped or {}), skipped_images=dict(skipped or {}),
        degenerate_boxes=degenerate, content_sha256=digest.hexdigest(),
        created_at=(created_at or datetime.now(UTC)).isoformat(timespec="seconds"), notes=list(notes),
    )  # fmt: skip
    (out_dir / "manifest.json").write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def background_subset(
    records: Sequence[ImageRecord], fraction: float, seed: int
) -> list[ImageRecord]:
    """All images with boxes plus at most ``fraction`` of the total as empty background images.

    Background images are chosen by hash order, so the choice is stable. ``fraction`` is the share
    of background images in the result (0 keeps none, 1 keeps all).
    """
    pos = [r for r in records if r.boxes]
    neg = sorted((r for r in records if not r.boxes), key=lambda r: _h(seed, r.key))
    if fraction >= 1.0:
        return [*pos, *neg]
    keep = int(len(pos) * fraction / (1.0 - fraction)) if fraction > 0 else 0
    return [*pos, *neg[:keep]]


def _h(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:bg:{key}".encode()).hexdigest()
