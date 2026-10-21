"""ONNX Runtime backend for YOLOv8-style detectors (PLAN §9.6; task C3).

Expects the standard Ultralytics ONNX export: input ``(1, 3, S, S)`` RGB in 0..1 and output
``(1, 4 + n_classes, n_boxes)`` with centre-format boxes in letterboxed pixels and per-class scores.
The pre- and post-processing here is plain NumPy so it can be tested without a model; parity with the
PyTorch outputs is checked when the ONNX file is exported (task C7).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from raasta.models.base import Detection, thresholds

PAD_VALUE = 114  # the grey Ultralytics pads letterboxed images with


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize ``img`` (``H x W x 3``) to fit a ``size`` square keeping the aspect ratio.

    Returns the padded image, the scale and the ``(pad_x, pad_y)`` offset of the picture inside it.
    """
    import cv2

    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    resized = (
        cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    )
    out = np.full((size, size, 3), PAD_VALUE, dtype=img.dtype)
    py, px = (size - nh) // 2, (size - nw) // 2
    out[py : py + nh, px : px + nw] = resized
    return out, scale, (float(px), float(py))


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float) -> list[int]:
    """Class-aware greedy NMS. Ties are broken by index, so the result is deterministic."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    keep: list[int] = []
    alive = np.ones(len(scores), dtype=bool)
    for i in order:
        if not alive[i]:
            continue
        keep.append(i)
        rest = np.flatnonzero(alive)
        rest = rest[(rest != i) & (classes[rest] == classes[i])]
        if len(rest):
            alive[rest[iou(boxes[i], boxes[rest]) > iou_thr]] = False
    return keep


def decode(
    raw: np.ndarray,
    classes: Sequence[str],
    thr: Mapping[str, float],
    iou_thr: float,
    max_det: int,
    scale: float,
    pad: tuple[float, float],
    shape: tuple[int, int],
) -> list[tuple[int, float, tuple[float, float, float, float]]]:
    """Detections ``(class_id, score, xyxy)`` in original-image pixels from one raw model output."""
    pred = np.asarray(raw, dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    pred = pred.T  # (n_boxes, 4 + n_classes)
    scores_all = pred[:, 4:]
    cls = scores_all.argmax(axis=1)
    score = scores_all[np.arange(len(cls)), cls]
    cut = np.array([thr[classes[c]] for c in cls], dtype=np.float32)
    ok = score >= cut
    if not ok.any():
        return []
    cx, cy, w, h = (pred[ok, i] for i in range(4))
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])
    cls, score = cls[ok], score[ok]
    keep = nms(boxes, score, cls, iou_thr)[:max_det]
    return [(int(cls[i]), float(score[i]), tuple(float(v) for v in boxes[i])) for i in keep]  # type: ignore[misc]


def providers() -> list[str]:
    """CUDA when onnxruntime offers it, else the CPU (one rule for every ONNX model)."""
    import onnxruntime as ort

    return [
        p
        for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if p in ort.get_available_providers()
    ]


class OnnxDetector:
    """A YOLOv8-style detector served by ONNX Runtime (CUDA when available, else CPU)."""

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
        session: Any = None,
    ) -> None:
        self.name, self.version, self.classes = name, version, list(classes)
        self.default_conf, self.imgsz, self.nms_iou = default_conf, imgsz, nms_iou
        self.max_det, self.batch, self.half = max_det, batch, half
        if session is None:
            import onnxruntime as ort

            session = ort.InferenceSession(str(weights), providers=providers())
        self.session = session
        self._input = session.get_inputs()[0].name

    def _read(self, path: Path) -> np.ndarray:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read image {path}")
        return img  # type: ignore[no-any-return]

    def predict(
        self, image_paths: Sequence[Path], conf: Mapping[str, float]
    ) -> list[list[Detection]]:
        # one image per call keeps boxes exact; batching is a speed-up only
        return [self._one(self._read(p), p.stem, conf) for p in image_paths]

    def predict_arrays(
        self, images: Sequence[np.ndarray], image_ids: Sequence[str], conf: Mapping[str, float]
    ) -> list[list[Detection]]:
        """Like ``predict`` for in-memory BGR images; ``image_ids`` label the results."""
        return [self._one(img, i, conf) for img, i in zip(images, image_ids, strict=True)]

    def _one(self, img: np.ndarray, image_id: str, conf: Mapping[str, float]) -> list[Detection]:
        thr = thresholds(self.classes, conf, self.default_conf)
        padded, scale, pad = letterbox(img, self.imgsz)
        x = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = self.session.run(None, {self._input: x})[0]
        hits = decode(raw, self.classes, thr, self.nms_iou, self.max_det, scale, pad, img.shape[:2])
        return [Detection(image_id, self.name, c, self.classes[c], s, b) for c, s, b in hits]


def onnx_names(session: Any) -> list[str] | None:
    """Class names that an Ultralytics ONNX export stores in its metadata (``{0: 'name', ...}``), or ``None``."""
    import ast

    try:
        raw = session.get_modelmeta().custom_metadata_map.get("names")
    except Exception:
        return None
    if not raw:
        return None
    names = ast.literal_eval(raw)
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


class OnnxClassifier:
    """A YOLOv8-style crop classifier on ONNX Runtime. Crops are square already (``models/crops.py``), so the
    Ultralytics resize-and-centre-crop reduces to a resize; inputs are RGB in 0..1."""

    def __init__(
        self,
        name: str,
        weights: Path,
        labels: list[str],
        version: str,
        *,
        imgsz: int,
        session: Any = None,
    ) -> None:
        self.name, self.version, self.labels, self.imgsz = name, version, list(labels), imgsz
        if session is None:
            import onnxruntime as ort

            session = ort.InferenceSession(str(weights), providers=providers())
        self.session = session
        self._input = session.get_inputs()[0].name

    def predict(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        import cv2

        out: list[tuple[str, float]] = []
        for crop in crops:
            img = cv2.resize(crop, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            p = np.asarray(self.session.run(None, {self._input: x})[0], dtype=np.float64).reshape(
                -1
            )
            if abs(p.sum() - 1.0) > 1e-3 or (p < 0).any():  # logits, not probabilities
                e = np.exp(p - p.max())
                p = e / e.sum()
            k = int(p.argmax())
            out.append((self.labels[k], float(p[k])))
        return out
