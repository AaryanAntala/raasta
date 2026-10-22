"""ONNX Runtime backend for RF-DETR detectors (Roboflow, Apache 2.0; commercial rebuild plan).

RF-DETR is a DETR-style detector: each of its queries gives one box and an independent sigmoid score per class slot,
and there is no NMS. The exported graph (``training/train_rfdetr.py``) takes one ``(1, 3, S, S)`` image and returns
``dets`` ``(1, Q, 4)`` (normalised centre-format boxes) and ``labels`` ``(1, Q, K)`` (class logits).

Pre- and post-processing are plain NumPy and Pillow, so the app needs neither PyTorch nor the ``rfdetr`` package:

- the whole frame is stretched to ``S x S`` (no letterbox) with Pillow's bilinear filter, which smooths when it shrinks,
  then scaled to 0..1 and normalised with the ImageNet mean and standard deviation. This is the resize of RF-DETR's own
  training and validation pipelines (rfdetr 1.11: PIL image -> ``Resize`` -> ``ToDtype`` -> ``Normalize``), so the
  model sees frames exactly as it learned them. ``RFDETR.predict`` resizes without that smoothing; it is not followed;
- scores are per-slot sigmoids; the ``Q x K`` query/slot pairs are ranked together and the top ``num_select`` kept
  before any threshold (one query may report two classes), ties broken by the lower flattened index, as in
  RF-DETR's post-processing.

The export writes the model's own slot layout into the ONNX metadata (``raasta_slot_names``: one class name per
output slot, ``null`` for the background slot and unused COCO ids), together with the input size and ``num_select``.
A file without that metadata is refused: guessing the layout from tensor widths has mislabelled classes before.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from raasta.models.base import Detection, thresholds

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
META_SLOTS = "raasta_slot_names"
META_RESOLUTION = "raasta_resolution"
META_NUM_SELECT = "raasta_num_select"
META_FAMILY = "raasta_family"
FAMILY = "rfdetr"


class RfdetrModelError(ValueError):
    """The ONNX file is not an RF-DETR export with Raasta's metadata, or does not match the expected classes."""


@dataclass(frozen=True)
class RfdetrMeta:
    slot_names: list[str | None]  # class name of every output slot; None = background or unused
    resolution: int
    num_select: int

    def to_props(self) -> dict[str, str]:
        return {
            META_FAMILY: FAMILY,
            META_SLOTS: json.dumps(self.slot_names),
            META_RESOLUTION: str(self.resolution),
            META_NUM_SELECT: str(self.num_select),
        }

    @classmethod
    def from_props(cls, props: Mapping[str, str]) -> RfdetrMeta:
        if props.get(META_FAMILY) != FAMILY or META_SLOTS not in props:
            raise RfdetrModelError(
                "the ONNX file carries no RF-DETR metadata (export it with training/train_rfdetr.py)"
            )
        slots = json.loads(props[META_SLOTS])
        if not isinstance(slots, list) or not all(s is None or isinstance(s, str) for s in slots):
            raise RfdetrModelError(
                f"{META_SLOTS} must be a list of class names or null, got {slots!r}"
            )
        return cls(slots, int(props[META_RESOLUTION]), int(props[META_NUM_SELECT]))


def preprocess(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """``(1, 3, size, size)`` float32 input from a BGR ``H x W x 3`` uint8 image.

    Same steps as RF-DETR's validation transform: Pillow ``BILINEAR`` resize of the 8-bit RGB image to a square
    (torchvision's ``resize`` on a PIL image calls exactly this), then ``/ 255`` and the ImageNet normalisation.
    """
    from PIL import Image

    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
        raise ValueError(f"expected an H x W x 3 uint8 image, got {img_bgr.dtype} {img_bgr.shape}")
    rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
    if rgb.shape[:2] != (size, size):
        rgb = np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR))
    x = (rgb.astype(np.float32) / np.float32(255.0) - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def select_topk(scores: np.ndarray, num_select: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The top ``num_select`` ``(score, query, slot)`` triples of a ``Q x K`` score grid, best first.

    Ties go to the lower flattened index (query-major), as in RF-DETR's own post-processing.
    """
    flat = scores.reshape(-1)
    n = min(num_select, flat.size)
    if n <= 0:
        empty = np.empty(0, dtype=np.int64)
        return flat[:0], empty, empty
    order = np.lexsort((np.arange(flat.size), -flat))[:n]
    k = scores.shape[1]
    return flat[order], order // k, order % k


def decode(
    boxes_cxcywh: np.ndarray,
    logits: np.ndarray,
    slot_names: Sequence[str | None],
    thr: Mapping[str, float],
    num_select: int,
    width: int,
    height: int,
) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    """``(class name, score, xyxy in pixels)`` for one image, best first.

    ``boxes_cxcywh`` is ``(Q, 4)`` normalised, ``logits`` is ``(Q, K)`` with ``K == len(slot_names)``. Background and
    unused slots (``None``) never enter the ranking; a pair is kept if its score reaches its class threshold.
    """
    if logits.ndim != 2 or logits.shape[1] != len(slot_names):
        raise RfdetrModelError(
            f"logits of shape {logits.shape} do not match {len(slot_names)} output slots"
        )
    if boxes_cxcywh.shape != (logits.shape[0], 4):
        raise RfdetrModelError(
            f"boxes of shape {boxes_cxcywh.shape} do not match {logits.shape[0]} queries"
        )
    live = np.array([i for i, s in enumerate(slot_names) if s is not None], dtype=np.int64)
    x = np.clip(logits[:, live].astype(np.float32), -88.0, 88.0)
    scores = 1.0 / (1.0 + np.exp(-x))
    score, query, col = select_topk(scores, num_select)
    names = [slot_names[int(live[c])] for c in col]
    cut = np.array([thr[str(n)] for n in names], dtype=np.float32)
    keep = score >= cut
    cx, cy, w, h = (boxes_cxcywh[query[keep]].astype(np.float32)[:, i] for i in range(4))
    scale = np.array([width, height, width, height], dtype=np.float32)
    xyxy = np.clip(
        np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1) * scale, 0.0, scale
    )
    kept_names = [n for n, k in zip(names, keep, strict=True) if k]
    return [
        (str(n), float(s), (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
        for n, s, b in zip(kept_names, score[keep], xyxy, strict=True)
    ]


def read_meta(session: Any) -> RfdetrMeta:
    return RfdetrMeta.from_props(session.get_modelmeta().custom_metadata_map)


def slot_classes(session: Any) -> list[str]:
    """The model's own class names, in slot order (for a model whose classes are all used, e.g. the COCO mask)."""
    names = [s for s in read_meta(session).slot_names if s is not None]
    if len(set(names)) != len(names):
        raise RfdetrModelError(f"the slot layout names a class twice: {names}")
    return names


class RfdetrOnnxDetector:
    """An RF-DETR detector served by ONNX Runtime (CUDA when available, else CPU).

    ``classes`` is the class list the pipeline expects (the taxonomy of the model's role); every named output slot
    must be one of them. A class with no slot is simply never reported. The input size is fixed by the export, so
    ``imgsz`` cannot be changed after loading.
    """

    def __init__(
        self,
        name: str,
        weights: Path,
        classes: list[str],
        version: str,
        *,
        default_conf: float,
        max_det: int,
        session: Any = None,
    ) -> None:
        self.name, self.version, self.classes = name, version, list(classes)
        self.default_conf, self.max_det = default_conf, max_det
        if session is None:
            import onnxruntime as ort

            from raasta.models.onnx_backend import providers

            session = ort.InferenceSession(str(weights), providers=providers())
        self.session = session
        self.meta = read_meta(session)
        unknown = sorted({s for s in self.meta.slot_names if s is not None} - set(self.classes))
        if unknown:
            raise RfdetrModelError(
                f"detector {name} has output classes {unknown} that are not in {self.classes}"
            )
        inp = session.get_inputs()[0]
        self._input = inp.name
        shape = list(inp.shape)
        if shape[1:] != [3, self.meta.resolution, self.meta.resolution]:
            raise RfdetrModelError(
                f"input shape {shape} does not match the recorded resolution {self.meta.resolution}"
            )
        outs = [o.name for o in session.get_outputs()]
        if "dets" not in outs or "labels" not in outs:
            raise RfdetrModelError(f"expected outputs 'dets' and 'labels', got {outs}")
        self._outs = ["dets", "labels"]
        self.nms_iou = None  # DETR heads need no NMS
        self.batch = 1

    @property
    def imgsz(self) -> int:
        return self.meta.resolution

    @imgsz.setter
    def imgsz(self, value: int) -> None:
        if int(value) != self.meta.resolution:
            raise RfdetrModelError(
                f"detector {self.name} was exported at {self.meta.resolution} px and cannot run at {value} px"
            )

    def _read(self, path: Path) -> np.ndarray:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read image {path}")
        return img

    def predict(
        self, image_paths: Sequence[Path], conf: Mapping[str, float]
    ) -> list[list[Detection]]:
        return [self._one(self._read(p), p.stem, conf) for p in image_paths]

    def predict_arrays(
        self, images: Sequence[np.ndarray], image_ids: Sequence[str], conf: Mapping[str, float]
    ) -> list[list[Detection]]:
        """Like ``predict`` for in-memory BGR images; ``image_ids`` label the results."""
        return [self._one(img, i, conf) for img, i in zip(images, image_ids, strict=True)]

    def raw(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The model's ``(boxes, logits)`` for one image: ``(Q, 4)`` and ``(Q, K)``."""
        dets, logits = self.session.run(
            self._outs, {self._input: preprocess(img_bgr, self.meta.resolution)}
        )
        return np.asarray(dets)[0], np.asarray(logits)[0]

    def _one(self, img: np.ndarray, image_id: str, conf: Mapping[str, float]) -> list[Detection]:
        thr = thresholds(self.classes, conf, self.default_conf)
        boxes, logits = self.raw(img)
        hits = decode(
            boxes,
            logits,
            self.meta.slot_names,
            thr,
            min(self.meta.num_select, self.max_det),
            img.shape[1],
            img.shape[0],
        )
        index = {c: i for i, c in enumerate(self.classes)}
        return [Detection(image_id, self.name, index[n], n, s, b) for n, s, b in hits]
