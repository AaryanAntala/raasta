"""Detector evaluation and CPU timing that do not depend on how a model was trained (commercial rebuild plan).

Every candidate is judged through the same code path the app uses (a ``Detector`` from ``models/``), on the same
YOLO-format split, with the COCO evaluation of ``pycocotools``, so an Ultralytics model and an RF-DETR model are scored
by identical rules:

- per class AP at IoU 0.5 and AP at IoU 0.5:0.95 (COCO 101-point interpolation, up to 300 boxes per image), from
  predictions above a near-zero score floor;
- per class precision and recall at the score threshold the app runs with (COCO matching at IoU 0.5), and at the
  threshold with the best F1;
- classes without a single ground-truth box in the split are ``None``, never zero.

``time_detector`` measures CPU latency from a decoded image to finished detections (pre-processing, the model and
post-processing), which is what a video job pays per frame.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from raasta.models.base import Detection

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
SCORE_FLOOR = 0.001
MAX_DETS = 300


@dataclass(frozen=True)
class GroundTruth:
    image_id: str
    path: Path
    width: int
    height: int
    boxes: list[tuple[int, float, float, float, float]]  # class id, x1, y1, x2, y2 in pixels


def dataset_classes(dataset_dir: Path) -> list[str]:
    names = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8"))["names"]
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def read_split(
    dataset_dir: Path, split: str, image_size: Callable[[Path], tuple[int, int]] | None = None
) -> list[GroundTruth]:
    """Ground truth of ``images/<split>`` with ``labels/<split>`` (the layout ``write_yolo_dataset`` produces)."""
    img_dir = dataset_dir / "images" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"no split folder {img_dir}")
    n_classes = len(dataset_classes(dataset_dir))
    size_of = image_size or _size
    out = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        w, h = size_of(img)
        boxes = []
        label = dataset_dir / "labels" / split / f"{img.stem}.txt"
        if not label.exists():
            raise FileNotFoundError(f"label file missing for {img.name}: {label}")
        for line in label.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if not p:
                continue
            if len(p) != 5:
                raise ValueError(f"{label}: expected 5 values per line, got {line!r}")
            c = int(p[0])
            if not 0 <= c < n_classes:
                raise ValueError(f"{label}: class id {c} outside 0..{n_classes - 1}")
            cx, cy, bw, bh = (float(v) for v in p[1:])
            boxes.append(
                (c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
            )
        out.append(GroundTruth(img.stem, img, w, h, boxes))
    return out


def _size(path: Path) -> tuple[int, int]:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read image {path}")
    return int(img.shape[1]), int(img.shape[0])


def coco_documents(
    truth: Sequence[GroundTruth], preds: Mapping[str, Sequence[Detection]], classes: Sequence[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The COCO ground-truth document and result list (category id = class index + 1)."""
    cat = {c: i + 1 for i, c in enumerate(classes)}
    images: list[dict[str, Any]] = []
    anns: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for k, g in enumerate(truth, start=1):
        images.append({"id": k, "file_name": g.path.name, "width": g.width, "height": g.height})
        for c, x1, y1, x2, y2 in g.boxes:
            w, h = x2 - x1, y2 - y1
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": c + 1, "bbox": [x1, y1, w, h],
                         "area": w * h, "iscrowd": 0})  # fmt: skip
        for d in preds.get(g.image_id, ()):
            if d.class_name not in cat:
                raise ValueError(
                    f"prediction class {d.class_name!r} is not in the dataset classes {list(classes)}"
                )
            x1, y1, x2, y2 = d.box_xyxy
            results.append({"image_id": k, "category_id": cat[d.class_name], "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "score": float(d.score)})  # fmt: skip
    gt = {"images": images, "annotations": anns,
          "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)]}  # fmt: skip
    return gt, results


def _pr_at(scores: np.ndarray, tp: np.ndarray, n_gt: int, thr: float) -> dict[str, float]:
    sel = scores >= thr
    n_tp = int(tp[sel].sum())
    n_pred = int(sel.sum())
    return {
        "threshold": float(thr),
        "precision": n_tp / n_pred if n_pred else 0.0,
        "recall": n_tp / n_gt if n_gt else 0.0,
        "n_pred": n_pred,
        "n_tp": n_tp,
    }


def coco_metrics(
    gt_doc: dict[str, Any],
    results: list[dict[str, Any]],
    classes: Sequence[str],
    operating: Mapping[str, float],
    cat_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Overall and per-class COCO numbers; ``operating`` gives each class's app threshold.

    ``cat_ids``: the category id of each class (default: class index + 1, as ``coco_documents`` writes); only these
    categories are evaluated, so a COCO ground truth with more classes can be scored on a few of them. Crowd regions
    (``iscrowd``) are not counted as boxes to find; detections matched to them are ignored, as COCO does.
    """
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        coco_gt = COCO()
        coco_gt.dataset = json.loads(json.dumps(gt_doc))
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(results) if results else COCO()
        if not results:
            coco_dt.dataset = {
                "images": gt_doc["images"],
                "annotations": [],
                "categories": gt_doc["categories"],
            }
            coco_dt.createIndex()
    ids = list(cat_ids) if cat_ids is not None else [k + 1 for k in range(len(classes))]
    if len(ids) != len(classes) or len(set(ids)) != len(ids):
        raise ValueError(f"need one distinct category id per class, got {ids} for {list(classes)}")
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [1, 10, MAX_DETS]
        ev.params.catIds = sorted(ids)
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval[
        "precision"
    ]  # [iou, recall, class, area, maxdet]; -1 where a class has no ground truth
    top = len(ev.params.maxDets) - 1
    area_index = {a: ev.params.areaRngLbl.index(a) for a in ("all", "small", "medium", "large")}
    all_area = area_index["all"]

    def mean_ap(p: np.ndarray) -> float | None:
        return float(np.mean(p[p > -1])) if (p > -1).any() else None

    per: dict[str, Any] = {}
    ap50s, aps = [], []
    for c, cat_id in zip(classes, ids, strict=True):
        k = ev.params.catIds.index(cat_id)  # the class axis follows the sorted category ids
        n_gt = sum(
            1
            for a in gt_doc["annotations"]
            if a["category_id"] == cat_id and not a.get("iscrowd", 0)
        )
        if n_gt == 0:
            per[c] = None
            continue
        ap50 = mean_ap(prec[0, :, k, all_area, top]) or 0.0
        ap = mean_ap(prec[:, :, k, all_area, top]) or 0.0
        scores, tp = _matches_at_iou50(ev, cat_id, all_area)
        f1_best = _best_f1(scores, tp, n_gt)
        per[c] = {
            "n_gt": n_gt,
            "ap50": ap50,
            "ap50_95": ap,
            # COCO's object sizes (under 32 x 32 px, up to 96 x 96, larger); None where a size has no box
            "ap50_95_by_size": {
                s: mean_ap(prec[:, :, k, area_index[s], top]) for s in ("small", "medium", "large")
            },
            "operating": _pr_at(scores, tp, n_gt, float(operating[c])),
            "best_f1": f1_best,
        }
        ap50s.append(ap50)
        aps.append(ap)
    return {
        "overall": {
            "ap50": float(np.mean(ap50s)) if ap50s else None,
            "ap50_95": float(np.mean(aps)) if aps else None,
            "classes_with_ground_truth": len(ap50s),
        },
        "per_class": per,
        "n_images": len(gt_doc["images"]),
        "n_boxes": sum(p["n_gt"] for p in per.values() if p is not None),
        "protocol": f"pycocotools bbox, maxDets {MAX_DETS}, score floor {SCORE_FLOOR}, area 'all'",
    }


def _matches_at_iou50(ev: Any, cat_id: int, area_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Scores of every non-ignored prediction of a class with whether COCO matched it at IoU 0.5, best first."""
    area = ev.params.areaRng[area_index]
    scores: list[float] = []
    tp: list[bool] = []
    for e in ev.evalImgs:
        if e is None or e["category_id"] != cat_id or e["aRng"] != area:
            continue
        keep = ~np.asarray(e["dtIgnore"][0], dtype=bool)
        scores.extend(float(v) for v in np.asarray(e["dtScores"], dtype=np.float64)[keep])
        tp.extend(bool(v) for v in np.asarray(e["dtMatches"][0])[keep] > 0)
    s = np.array(scores, dtype=np.float64)
    t = np.array(tp, dtype=np.bool_)
    order = np.argsort(-s, kind="stable")
    return s[order], t[order]


def _best_f1(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> dict[str, float]:
    if not len(scores):
        return {"threshold": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    ctp = np.cumsum(tp)
    precision = ctp / np.arange(1, len(tp) + 1)
    recall = ctp / max(n_gt, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = int(np.argmax(f1))
    return {"threshold": float(scores[i]), "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i])}  # fmt: skip


def predict_split(
    detector: Any,
    truth: Sequence[GroundTruth],
    floor: float = SCORE_FLOOR,
    progress: Callable[[int], None] | None = None,
) -> dict[str, list[Detection]]:
    """Every image of the split through ``detector.predict_arrays`` at the score floor."""
    import cv2

    conf = {c: floor for c in detector.classes}
    out: dict[str, list[Detection]] = {}
    for i, g in enumerate(truth):
        img = cv2.imread(str(g.path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read image {g.path}")
        if (img.shape[1], img.shape[0]) != (g.width, g.height):
            raise ValueError(f"{g.path}: size changed since the ground truth was read")
        out[g.image_id] = detector.predict_arrays([img], [g.image_id], conf)[0]
        if progress:
            progress(i + 1)
    return out


def evaluate_detector(
    detector: Any,
    dataset_dir: Path,
    split: str,
    operating: Mapping[str, float],
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """COCO metrics of ``detector`` on one split; ``operating`` maps each detector class to its app threshold."""
    classes = dataset_classes(dataset_dir)
    if list(detector.classes) != classes:
        raise ValueError(
            f"detector classes {detector.classes} differ from the dataset classes {classes}"
        )
    truth = read_split(dataset_dir, split)
    preds = predict_split(detector, truth, progress=progress)
    gt_doc, results = coco_documents(truth, preds, classes)
    return coco_metrics(gt_doc, results, classes, operating)


def evaluate_on_coco(
    detector: Any,
    images_dir: Path,
    annotations: Path,
    classes: Sequence[str],
    operating: Mapping[str, float],
    limit: int | None = None,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """COCO metrics of ``detector`` on a ground truth in COCO's own format (e.g. COCO val2017), for ``classes`` only.

    The ground truth's crowd regions and category ids are kept as they are. ``detector`` reports the other classes at
    no threshold the app uses, so they are switched off (threshold above 1), as the app does. ``limit``: the first
    images by id only.
    """
    import cv2

    doc = json.loads(annotations.read_text(encoding="utf-8"))
    by_name = {c["name"]: int(c["id"]) for c in doc["categories"]}
    unknown = [c for c in classes if c not in by_name or c not in detector.classes]
    if unknown:
        raise ValueError(f"classes {unknown} are missing from the ground truth or the detector")
    images = sorted(doc["images"], key=lambda i: i["id"])[:limit]
    keep = {i["id"] for i in images}
    wanted = {by_name[c] for c in classes}
    gt_doc = {
        "images": images,
        "annotations": [
            a for a in doc["annotations"] if a["image_id"] in keep and a["category_id"] in wanted
        ],
        "categories": doc["categories"],
    }
    conf = {c: (SCORE_FLOOR if c in classes else 1.01) for c in detector.classes}
    results: list[dict[str, Any]] = []
    for n, im in enumerate(images, start=1):
        img = cv2.imread(str(images_dir / im["file_name"]), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read image {images_dir / im['file_name']}")
        if (img.shape[1], img.shape[0]) != (im["width"], im["height"]):
            raise ValueError(f"{im['file_name']}: size differs from the ground truth")
        for d in detector.predict_arrays([img], [str(im["id"])], conf)[0]:
            if d.class_name in classes:
                x1, y1, x2, y2 = d.box_xyxy
                results.append({"image_id": im["id"], "category_id": by_name[d.class_name],
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(d.score)})  # fmt: skip
        if progress:
            progress(n)
    return coco_metrics(gt_doc, results, classes, operating, [by_name[c] for c in classes])


def time_detector(
    detector: Any, images: Sequence[np.ndarray], conf: Mapping[str, float], warmup: int = 10
) -> dict[str, float]:
    """Per-image latency (ms) of ``predict_arrays`` on in-memory images, after ``warmup`` untimed calls."""
    if len(images) <= warmup:
        raise ValueError(f"need more than {warmup} images to time, got {len(images)}")
    for img in images[:warmup]:
        detector.predict_arrays([img], ["warmup"], conf)
    times = []
    for img in images[warmup:]:
        t0 = time.perf_counter()
        detector.predict_arrays([img], ["t"], conf)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "n": len(times),
        "median_ms": statistics.median(times),
        "mean_ms": statistics.fmean(times),
        "p90_ms": times[min(len(times) - 1, round(0.9 * (len(times) - 1)))],
        "images_per_s": 1000.0 / statistics.fmean(times),
    }
