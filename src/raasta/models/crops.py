"""The crop given to the sign classifier (Classifier C). Training data (``training/convert/mapillary_data.py``,
``training/convert/synthetic_signs.py``) and the GPU job both call ``square_crop``, so the model sees at inference exactly what it saw in training."""

from __future__ import annotations

from typing import Any

CROP_PX = 128  # side of the stored crop
CROP_PAD = 0.15  # context added on each side, as a share of the box's longer side


def square_box(
    box: tuple[float, float, float, float], width: int, height: int, pad: float = CROP_PAD
) -> tuple[int, int, int, int]:
    """A square around ``box`` (longer side plus ``pad`` on each side), moved inside the image where possible."""
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
    side = min(side, float(width), float(height))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    a = min(max(cx - side / 2.0, 0.0), width - side)
    b = min(max(cy - side / 2.0, 0.0), height - side)
    return round(a), round(b), round(a + side), round(b + side)


def square_crop(img: Any, box: tuple[float, float, float, float], size: int = CROP_PX) -> Any:
    """The classifier crop of ``box`` from ``img`` (``H x W x 3``), resized to ``size`` x ``size``."""
    import cv2

    h, w = img.shape[:2]
    a, b, c, d = square_box(box, w, h)
    patch = img[b:d, a:c]
    return cv2.resize(
        patch,
        (size, size),
        interpolation=cv2.INTER_AREA if patch.shape[0] > size else cv2.INTER_LINEAR,
    )
