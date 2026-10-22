"""ONNX Runtime backend for the sign-type classifier (Classifier C): DINOv2-Small with a linear layer.

DINOv2 (Meta, Apache 2.0, last blocks fine-tuned) turns a square sign crop into features; a linear layer on the class
token and the mean patch token (DINOv2's own linear-evaluation head) gives one score per sign type. ``training/train_classifier.py`` trains the
layer and exports backbone and layer together to one ONNX file whose output is the softmax over the labels, with the
label list, input size and normalisation in the file's metadata (a file without them is refused).

Pre-processing, the same as in training: the BGR crop (already square, ``models/crops.py``) is converted to RGB,
resized to ``S x S`` with Pillow's bilinear filter, scaled to 0..1 and normalised with the ImageNet mean and standard
deviation.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
META_FAMILY, FAMILY = "raasta_family", "dinov2_classifier"
META_LABELS, META_IMGSZ = "raasta_labels", "raasta_imgsz"


class Dinov2ModelError(ValueError):
    """The ONNX file is not a Raasta DINOv2 classifier export, or its labels are not the expected ones."""


@dataclass(frozen=True)
class Dinov2Meta:
    labels: list[str]
    imgsz: int

    def to_props(self) -> dict[str, str]:
        return {
            META_FAMILY: FAMILY,
            META_LABELS: json.dumps(self.labels),
            META_IMGSZ: str(self.imgsz),
        }

    @classmethod
    def from_props(cls, props: Mapping[str, str]) -> Dinov2Meta:
        if props.get(META_FAMILY) != FAMILY or META_LABELS not in props:
            raise Dinov2ModelError(
                "the ONNX file carries no classifier metadata (export it with training/train_classifier.py)"
            )
        labels = json.loads(props[META_LABELS])
        if (
            not isinstance(labels, list)
            or not labels
            or not all(isinstance(x, str) for x in labels)
        ):
            raise Dinov2ModelError(
                f"{META_LABELS} must be a non-empty list of names, got {labels!r}"
            )
        return cls(labels, int(props[META_IMGSZ]))


def preprocess(crops_bgr: Sequence[np.ndarray], size: int) -> np.ndarray:
    """``(N, 3, size, size)`` float32 input from BGR ``H x W x 3`` uint8 crops."""
    from PIL import Image

    out = np.empty((len(crops_bgr), 3, size, size), dtype=np.float32)
    for k, crop in enumerate(crops_bgr):
        if crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
            raise ValueError(f"expected an H x W x 3 uint8 crop, got {crop.dtype} {crop.shape}")
        rgb = np.ascontiguousarray(crop[:, :, ::-1])
        if rgb.shape[:2] != (size, size):
            rgb = np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR))
        x = (rgb.astype(np.float32) / np.float32(255.0) - IMAGENET_MEAN) / IMAGENET_STD
        out[k] = x.transpose(2, 0, 1)
    return out


class Dinov2OnnxClassifier:
    """Sign type of each crop: ``(label, probability)``. ``labels`` are the labels the pipeline accepts; the
    model's own labels must all be among them (its order is the order of its outputs)."""

    def __init__(
        self,
        name: str,
        weights: Path,
        labels: list[str],
        version: str,
        *,
        session: Any = None,
        batch: int = 32,
    ) -> None:
        self.name, self.version, self.batch = name, version, batch
        if session is None:
            import onnxruntime as ort

            from raasta.models.onnx_backend import providers

            session = ort.InferenceSession(str(weights), providers=providers())
        self.session = session
        self.meta = Dinov2Meta.from_props(session.get_modelmeta().custom_metadata_map)
        unknown = sorted(set(self.meta.labels) - set(labels))
        if unknown:
            raise Dinov2ModelError(
                f"classifier {name} predicts {unknown}, which are not in {labels}"
            )
        inp = session.get_inputs()[0]
        if list(inp.shape)[1:] != [3, self.meta.imgsz, self.meta.imgsz]:
            raise Dinov2ModelError(
                f"input shape {inp.shape} does not match the recorded size {self.meta.imgsz}"
            )
        self._input = inp.name
        self.labels = list(self.meta.labels)
        self.imgsz = self.meta.imgsz

    def probabilities(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """``(N, n_labels)`` softmax outputs."""
        if not len(crops):
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        parts = [
            np.asarray(
                self.session.run(
                    None, {self._input: preprocess(crops[i : i + self.batch], self.imgsz)}
                )[0]
            )
            for i in range(0, len(crops), self.batch)
        ]
        p = np.concatenate(parts, axis=0)
        if p.shape != (len(crops), len(self.labels)):
            raise Dinov2ModelError(
                f"output of shape {p.shape} for {len(crops)} crops and {len(self.labels)} labels"
            )
        return p

    def predict(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        p = self.probabilities(crops)
        k = p.argmax(axis=1)
        return [(self.labels[int(i)], float(p[n, i])) for n, i in enumerate(k)]
