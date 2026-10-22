"""Detections from the two methods available without training, in the format ``raasta.tunnel.evaluate`` scores.

* ``mapillary``: Mapillary's own ``object--street-light`` boxes, kept with each test image when it was collected.
* ``spots``: the bright compact spots of ``find_spots``, as small boxes, scored by peak brightness. Only the upper
  ``top_share`` of the image is searched, as the trained detector's tiles are.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from raasta.tunnel.config import TunnelConfig
from raasta.tunnel.lights import find_spots


def mapillary_boxes(record: dict[str, Any], width: int, height: int) -> list[list[float]]:
    return [
        [b[0] * width, b[1] * height, b[2] * width, b[3] * height, 1.0]
        for b in record.get("mapillary_lamps", [])
    ]


def spot_boxes(rgb: np.ndarray, cfg: TunnelConfig, top_share: float) -> list[list[float]]:
    limit = rgb.shape[0] * top_share
    out = []
    for s in find_spots(rgb, cfg):
        if s.v <= limit:
            r = max(4.0, float(np.sqrt(s.area)))
            out.append([s.u - r, s.v - r, s.u + r, s.v + r, round(s.peak / 255, 4)])
    return out


def main(argv: list[str] | None = None) -> int:
    from PIL import Image

    ap = argparse.ArgumentParser(prog="python -m raasta.tunnel.baselines")
    ap.add_argument("--folder", type=Path, default=Path("data/raw/lamps/tunnels"))
    ap.add_argument("--top-share", type=float, default=0.65)
    a = ap.parse_args(argv)
    cfg = TunnelConfig()
    index = [json.loads(line) for line in (a.folder / "tunnel_images.jsonl").open(encoding="utf-8")]
    with (a.folder / "detections_mapillary.jsonl").open("w", encoding="utf-8") as fm, \
         (a.folder / "detections_spots.jsonl").open("w", encoding="utf-8") as fs:  # fmt: skip
        for r in index:
            path = a.folder / "images" / f"{r['id']}.jpg"
            if not path.exists():
                continue
            rgb = np.asarray(Image.open(path).convert("RGB"))
            h, w = rgb.shape[:2]
            fm.write(json.dumps({"id": r["id"], "boxes": mapillary_boxes(r, w, h)}) + "\n")
            fs.write(json.dumps({"id": r["id"], "boxes": spot_boxes(rgb, cfg, a.top_share)}) + "\n")
    print(
        "wrote", a.folder / "detections_mapillary.jsonl", "and", a.folder / "detections_spots.jsonl"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
