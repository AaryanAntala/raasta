"""Train and evaluate one YOLO detector (PLAN §9.3-9.4; tasks C4, C5). Runs on Kaggle or any GPU box.

``train_detector`` fine-tunes from a starting weights file on a converted YOLO dataset, then evaluates the best
checkpoint on the validation and test splits and writes, next to the weights: ``metrics.json`` (per class
precision, recall and AP at IoU 0.5 for each split), ``train_manifest.json`` (what went into the weights: dataset
manifests and hashes, starting weights and their hash, library versions, settings, GPU, timing) and ``weights.pt``
with its sha256. Ultralytics is imported only inside the functions that need it.

``time_hours`` is a hard cap on training time, so a run cannot run on unattended.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TrainSettings:
    data: Path  # data.yaml of the converted dataset
    init_weights: str  # a local path or an Ultralytics name such as yolov8s.pt
    out_dir: Path
    run_name: str
    imgsz: int = 640
    epochs: int = 50
    batch: int = 32
    patience: int = 15
    time_hours: float = 1.0
    seed: int = 0
    workers: int = 2
    extra: dict[str, Any] | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def per_class_metrics(metrics: Any) -> dict[str, Any]:
    """Overall and per-class numbers from an Ultralytics validation result.

    Classes with no instance in the split are not in ``ap_class_index``; they are reported as ``None`` so a
    missing class is visible and is never mistaken for a zero score.
    """
    names = metrics.names
    box = metrics.box
    per: dict[str, Any] = {names[i]: None for i in sorted(names)}
    for k, c in enumerate(box.ap_class_index):
        per[names[int(c)]] = {
            "precision": float(box.p[k]),
            "recall": float(box.r[k]),
            "ap50": float(box.ap50[k]),
            "ap50_95": float(box.ap[k]),
        }
    return {
        "overall": {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "ap50": float(box.map50),
            "ap50_95": float(box.map),
        },
        "per_class": per,
    }


def environment() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        import ultralytics

        info.update(torch=torch.__version__, ultralytics=ultralytics.__version__)
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["gpu"] = None
    return info


def _read_manifests(data: Path) -> list[dict[str, Any]]:
    m = data.parent / "manifest.json"
    return [json.loads(m.read_text(encoding="utf-8"))] if m.exists() else []


def train_detector(s: TrainSettings) -> dict[str, Any]:
    """Train, evaluate and write the outputs; returns the metrics document."""
    from ultralytics import YOLO

    s.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    init = Path(s.init_weights)
    model = YOLO(s.init_weights)
    model.train(
        data=str(s.data), imgsz=s.imgsz, epochs=s.epochs, batch=s.batch, patience=s.patience,
        time=s.time_hours, seed=s.seed, deterministic=True, workers=s.workers,
        project=str(s.out_dir / "runs"), name=s.run_name, exist_ok=True, plots=False, verbose=False,
        **(s.extra or {}),
    )  # fmt: skip
    trained_s = time.time() - started
    best = s.out_dir / "runs" / s.run_name / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"training produced no best.pt at {best}")
    final = YOLO(str(best))
    metrics: dict[str, Any] = {"run": s.run_name, "imgsz": s.imgsz}
    for split in ("val", "test"):
        res = final.val(
            data=str(s.data),
            split=split,
            imgsz=s.imgsz,
            batch=s.batch,
            conf=0.001,
            iou=0.6,
            verbose=False,
            plots=False,
        )
        metrics[split] = per_class_metrics(res)  # fmt: skip
    weights = s.out_dir / f"{s.run_name}.pt"
    shutil.copy2(best, weights)
    digest = sha256_file(weights)
    (s.out_dir / f"{s.run_name}.pt.sha256").write_text(digest + "\n")
    manifest = {
        "run": s.run_name,
        "weights_sha256": digest,
        "init_weights": s.init_weights,
        "init_weights_sha256": sha256_file(init) if init.exists() else None,
        "dataset_manifests": _read_manifests(s.data),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in s.__dict__.items()},
        "environment": environment(),
        "seconds": round(time.time() - started, 1),
        "seconds_training": round(trained_s, 1),
    }
    (s.out_dir / f"{s.run_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (s.out_dir / f"{s.run_name}_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return metrics


# --------------------------------------------------------------------------------------------
# crop classifiers (C, D, E)
# --------------------------------------------------------------------------------------------
def classification_report(truth: list[str], pred: list[str], labels: list[str]) -> dict[str, Any]:
    """Accuracy, macro-F1 and per-class precision, recall, F1 and support; classes without test items are ``None``."""
    per: dict[str, Any] = {}
    f1s = []
    for c in labels:
        tp = sum(1 for t, p in zip(truth, pred, strict=True) if t == c and p == c)
        n_true = sum(1 for t in truth if t == c)
        n_pred = sum(1 for p in pred if p == c)
        if n_true == 0:
            per[c] = None
            continue
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_true
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": prec, "recall": rec, "f1": f1, "support": n_true}
        f1s.append(f1)
    confusion: dict[str, dict[str, int]] = {}
    for t, p in zip(truth, pred, strict=True):
        if t != p:
            confusion.setdefault(t, {})
            confusion[t][p] = confusion[t].get(p, 0) + 1
    return {
        "accuracy": sum(1 for t, p in zip(truth, pred, strict=True) if t == p) / max(len(truth), 1),
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "n": len(truth),
        "per_class": per,
        "confusions": confusion,
    }


def _folder_items(split_dir: Path) -> list[tuple[Path, str]]:
    return sorted((p, p.parent.name) for p in split_dir.glob("*/*.jpg"))


def train_classifier(s: TrainSettings) -> dict[str, Any]:
    """Train an image classifier on an ImageFolder (``train``, ``val``, ``test``) and evaluate it per class.

    Left-right flips are switched off: they would turn a curve-left sign into a curve-right one.
    """
    from ultralytics import YOLO

    s.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model = YOLO(s.init_weights)
    model.train(
        data=str(s.data), imgsz=s.imgsz, epochs=s.epochs, batch=s.batch, patience=s.patience, time=s.time_hours,
        seed=s.seed, deterministic=True, workers=s.workers, fliplr=0.0,
        project=str(s.out_dir / "runs"), name=s.run_name, exist_ok=True, plots=False, verbose=False,
        **(s.extra or {}),
    )  # fmt: skip
    trained_s = time.time() - started
    best = s.out_dir / "runs" / s.run_name / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"training produced no best.pt at {best}")
    final = YOLO(str(best))
    names = final.names
    labels = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    metrics: dict[str, Any] = {"run": s.run_name, "imgsz": s.imgsz, "labels": labels}
    for split in ("val", "test"):
        items = _folder_items(Path(s.data) / split)
        pred: list[str] = []
        for i in range(0, len(items), 256):
            for res in final.predict(
                [str(p) for p, _ in items[i : i + 256]], imgsz=s.imgsz, verbose=False
            ):
                pred.append(labels[int(res.probs.top1)])
        metrics[split] = classification_report([t for _, t in items], pred, labels)
    weights = s.out_dir / f"{s.run_name}.pt"
    shutil.copy2(best, weights)
    digest = sha256_file(weights)
    (s.out_dir / f"{s.run_name}.pt.sha256").write_text(digest + "\n")
    data_manifest = Path(s.data) / "manifest.json"
    manifest = {
        "run": s.run_name, "weights_sha256": digest, "init_weights": s.init_weights,
        "dataset_manifests": [json.loads(data_manifest.read_text())] if data_manifest.exists() else [],
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in s.__dict__.items()},
        "environment": environment(), "seconds": round(time.time() - started, 1), "seconds_training": round(trained_s, 1),
    }  # fmt: skip
    (s.out_dir / f"{s.run_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (s.out_dir / f"{s.run_name}_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return metrics
