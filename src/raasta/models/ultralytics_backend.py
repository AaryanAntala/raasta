"""Ultralytics YOLO backend (PoC detectors and crop classifiers; task C3).

The library is imported only when a model is loaded, so importing this module needs neither
``ultralytics`` nor ``torch``. Ultralytics is AGPL-3.0: models served through here carry the ``poc``
licence tier (PLAN Appendix C gives the production replacement).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from raasta.models.base import Detection, thresholds


def _np(x: Any) -> np.ndarray:
    """A NumPy array from a torch tensor or anything array-like."""
    return np.asarray(x.cpu().numpy() if hasattr(x, "cpu") else x)


def _has_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _load(weights: Path) -> Any:
    from ultralytics import YOLO

    return YOLO(str(weights))


def model_names(model: Any) -> list[str]:
    """Class names of an Ultralytics model in id order."""
    names = model.names
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


class UltralyticsDetector:
    def __init__(
        self,
        name: str,
        weights: Path,
        classes: list[str],
        version: str,
        *,
        default_conf: float,
        imgsz: int,
        nms_iou: float,
        max_det: int,
        batch: int,
        half: bool = True,
        model: Any = None,
    ) -> None:
        self.name, self.version, self.classes = name, version, list(classes)
        self.default_conf, self.imgsz, self.nms_iou = default_conf, imgsz, nms_iou
        self.max_det, self.batch, self.half = max_det, batch, half
        self.model = model if model is not None else _load(weights)

    def predict(
        self, image_paths: Sequence[Path], conf: Mapping[str, float]
    ) -> list[list[Detection]]:
        thr = thresholds(self.classes, conf, self.default_conf)
        return self._run([str(p) for p in image_paths], [Path(p).stem for p in image_paths], thr)

    def predict_arrays(
        self, images: Sequence[np.ndarray], image_ids: Sequence[str], conf: Mapping[str, float]
    ) -> list[list[Detection]]:
        """Like ``predict`` for in-memory BGR images (tiles, crops); ``image_ids`` label the results."""
        return self._run(
            list(images), list(image_ids), thresholds(self.classes, conf, self.default_conf)
        )

    def _run(
        self, sources: list[Any], ids: list[str], thr: dict[str, float]
    ) -> list[list[Detection]]:
        floor = min(thr.values())  # run at the lowest threshold, then apply each class's own
        use_half = self.half and _has_gpu()
        out: list[list[Detection]] = []
        for i in range(0, len(sources), self.batch):
            chunk, chunk_ids = sources[i : i + self.batch], ids[i : i + self.batch]
            results = self.model.predict(
                chunk, conf=floor, iou=self.nms_iou, imgsz=self.imgsz,
                max_det=self.max_det, half=use_half, agnostic_nms=False, augment=False, verbose=False,
            )  # fmt: skip
            for image_id, res in zip(chunk_ids, results, strict=True):
                boxes = res.boxes
                xyxy, score, cls = _np(boxes.xyxy), _np(boxes.conf), _np(boxes.cls).astype(int)
                out.append(
                    [
                        Detection(
                            image_id,
                            self.name,
                            int(c),
                            self.classes[int(c)],
                            float(s),
                            tuple(float(v) for v in b),
                        )  # type: ignore[arg-type]
                        for b, s, c in zip(xyxy, score, cls, strict=True)
                        if s >= thr[self.classes[int(c)]]
                    ]
                )
        return out


class UltralyticsClassifier:
    def __init__(
        self,
        name: str,
        weights: Path,
        labels: list[str],
        version: str,
        *,
        imgsz: int = 224,
        batch: int = 64,
        half: bool = True,
        model: Any = None,
    ) -> None:
        self.name, self.version, self.labels = name, version, list(labels)
        self.imgsz, self.batch, self.half = imgsz, batch, half
        self.model = model if model is not None else _load(weights)

    def predict(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        use_half = self.half and _has_gpu()
        out: list[tuple[str, float]] = []
        for i in range(0, len(crops), self.batch):
            for res in self.model.predict(
                list(crops[i : i + self.batch]), imgsz=self.imgsz, half=use_half, verbose=False
            ):
                top = int(res.probs.top1)
                out.append((self.labels[top], float(_np(res.probs.top1conf))))
        return out
