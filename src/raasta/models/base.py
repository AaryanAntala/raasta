"""The only detector-facing interface (IMPLEMENTATION §2). Pipeline code depends on this, never on a library."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Detection:
    image_id: str
    model: str
    class_id: int
    class_name: str
    score: float
    box_xyxy: tuple[float, float, float, float]


class Detector(Protocol):
    name: str
    version: str
    classes: list[str]

    def predict(
        self, image_paths: Sequence[Path], conf: Mapping[str, float]
    ) -> list[list[Detection]]:
        """One list of detections per image. ``conf`` is the score threshold per class name."""
        ...


class CropClassifier(Protocol):
    name: str
    version: str
    labels: list[str]

    def predict(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        """``(label, score)`` per crop (BGR ``H x W x 3`` uint8 arrays)."""
        ...


def thresholds(
    classes: Sequence[str], conf: Mapping[str, float], default: float
) -> dict[str, float]:
    """The score threshold of every class: the given one, else ``default``."""
    return {c: float(conf.get(c, default)) for c in classes}
