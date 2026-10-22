"""ONNX Runtime helpers shared by every model (execution providers, class-aware NMS).

The detectors themselves are in ``rfdetr_onnx.py`` (RF-DETR, Apache 2.0) and the sign-type classifier in
``dinov2_classifier.py``; the face and plate blur (EgoBlur) is TorchScript, in ``egoblur.py``.
"""

from __future__ import annotations

import numpy as np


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


def providers() -> list[str]:
    """CUDA when onnxruntime offers it, else the CPU (one rule for every ONNX model)."""
    import onnxruntime as ort

    return [
        p
        for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if p in ort.get_available_providers()
    ]
