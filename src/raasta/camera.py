"""Camera geometry estimated from the frames of one sequence (PLAN §8.4; real imagery only).

``horizon_row``: the image row of the road's vanishing point. A dashcam is seldom level (the corridor's GoPro
looks down by about 5 degrees), and ground projection measures depth from this row, so assuming the image
centre would put every object at the wrong distance. Lane markings and road edges are straight lines that meet
at the vanishing point: per frame, line segments leaning left and right below the middle of the image are found
(Canny edges, probabilistic Hough), their pairwise intersections are taken, and the median row over the
sequence is the estimate. ``None`` when too few frames give an answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

MIN_ANGLE_DEG, MAX_ANGLE_DEG = (
    20.0,
    70.0,
)  # lane lines seen from a car lean this much from horizontal
BAND = (0.30, 0.95)  # rows searched for lines and for the answer, as fractions of the height
MIN_FRAMES = 5


def _intersections(segs: np.ndarray) -> list[tuple[float, float]]:
    left, right = [], []
    for x1, y1, x2, y2 in segs:
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        a = abs(ang) % 180.0
        a = min(a, 180.0 - a)
        if not (MIN_ANGLE_DEG <= a <= MAX_ANGLE_DEG):
            continue
        (left if (y2 - y1) * (x2 - x1) < 0 else right).append((x1, y1, x2, y2))
    pts = []
    for a in left:
        for b in right:
            x1, y1, x2, y2 = a
            x3, y3, x4, y4 = b
            d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(d) < 1e-9:
                continue
            px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / d
            py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / d
            pts.append((px, py))
    return pts


def frame_vanishing_row(path: str | Path, bottom: float | None = None) -> float | None:
    """Median row of left/right line intersections in one frame, or ``None``."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    scale = 960.0 / w if w > 960 else 1.0
    if scale != 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    hh, ww = img.shape
    top = int(BAND[0] * hh + (hh * 0.15))  # lines are taken from below the expected horizon
    bot = int(min(BAND[1] * hh, (bottom * scale) if bottom else hh))
    if bot - top < 20:
        return None
    roi = cv2.Canny(cv2.GaussianBlur(img[top:bot], (5, 5), 0), 60, 160)
    segs = cv2.HoughLinesP(roi, 1, np.pi / 180, threshold=40, minLineLength=hh // 12, maxLineGap=10)
    if segs is None:
        return None
    segs = np.asarray(segs, dtype=float).reshape(-1, 4)  # OpenCV 4 gives (n, 1, 4), OpenCV 5 (n, 4)
    segs[:, [1, 3]] += top
    pts = [
        (x, y)
        for x, y in _intersections(segs)
        if -0.25 * ww <= x <= 1.25 * ww and BAND[0] * hh <= y <= 0.8 * hh
    ]
    if len(pts) < 3:
        return None
    return float(np.median([y for _, y in pts]) / scale)


def horizon_row(
    paths: Sequence[str | Path], bottom: float | None = None, max_frames: int = 60
) -> tuple[float | None, int]:
    """``(median vanishing row over the sequence, number of frames that gave one)``."""
    step = max(1, len(paths) // max_frames)
    rows = [
        r
        for p in list(paths)[::step][:max_frames]
        if (r := frame_vanishing_row(p, bottom)) is not None
    ]
    if len(rows) < MIN_FRAMES:
        return None, len(rows)
    return float(np.median(rows)), len(rows)
