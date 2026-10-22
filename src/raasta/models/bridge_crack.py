"""Bridge-crack triage demo (surrogate): a U-Net (ResNet-34) exported to ONNX, run on one photo.

Trained on a small public bridge-crack set, not on Indian structures, and it sees visible cracking only. It is a
capability demonstration, not an inspection. The API never imports this module; it runs it as a separate process
(``python -m raasta.models.bridge_crack IN.jpg OUT.png WEIGHTS.onnx``) and reads the JSON printed on stdout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SIZE = 512
THRESHOLD = 0.5
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MIN_REGION_PX = 40  # specks smaller than this (at 512 px) are not counted as cracks
# crack share of the photo (percent) -> band; demonstration thresholds, not from IRC:SP:35
BANDS = ((0.1, "no visible cracking"), (1.0, "light"), (3.0, "moderate"), (float("inf"), "heavy"))


def band(share_pct: float) -> str:
    return next(label for limit, label in BANDS if share_pct < limit)


def analyse(image_path: Path, overlay_path: Path, weights: Path) -> dict[str, Any]:
    import cv2
    import numpy as np
    import onnxruntime as ort

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a readable image")
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(
        cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
    logits = session.run(None, {session.get_inputs()[0].name: x})[0][0, 0]
    mask = (1.0 / (1.0 + np.exp(-logits)) > THRESHOLD).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_REGION_PX]
    mask = np.isin(labels, keep).astype(np.uint8)
    share = float(mask.mean() * 100.0)
    big = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    out = img.copy()
    out[big] = (0.35 * out[big] + 0.65 * np.array([40, 40, 235])).astype(np.uint8)  # BGR red
    cv2.imwrite(str(overlay_path), out)
    return {
        "crack_share_pct": round(share, 2),
        "regions": len(keep),
        "band": band(share),
        "width": w,
        "height": h,
    }


if __name__ == "__main__":
    print(json.dumps(analyse(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))))
