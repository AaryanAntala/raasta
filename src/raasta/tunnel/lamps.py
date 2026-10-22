"""Lit lamps from the trained detector's boxes.

The detector (RF-DETR, trained on Open Images lamp boxes; ``notebooks/gpu/tunnel_lamps.py``) finds fixtures, but on
tunnel images it also boxes poles and tree trunks (Open Images draws street lights with their posts), boxes one lamp
several times, and gives low scores. Two checks clean that up:

* a lit lamp has a bright core: at least ``lamp_core_min_px`` pixels at ``spot_min_luminance`` or above in its box;
* boxes whose brightest pixels are within ``lamp_merge_px`` of each other are the same lamp; the highest score is kept.

Each lamp is placed at the centre of the bright core around its brightest pixel: where the light is, whatever
the box around it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from raasta.tunnel.config import TunnelConfig
from raasta.tunnel.lights import luminance


@dataclass(frozen=True)
class Lamp:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in image pixels
    score: float
    u: float  # centre of the bright core around the brightest pixel: column
    v: float  # row
    peak: float  # brightest luminance, 0-255
    core_px: int = 1  # pixels in the bright core

    @property
    def sigma_px(self) -> float:
        """How precisely the centre is known: a pixel, more for a large (saturated, blurred) core."""
        return 1.0 + 0.2 * float(np.sqrt(self.core_px))


def lit_lamps(boxes: list[list[float]], rgb: np.ndarray, cfg: TunnelConfig) -> list[Lamp]:
    """Lit lamps among the detector's ``[x1, y1, x2, y2, score]`` boxes, best score first."""
    y = luminance(rgb)
    h, w = y.shape
    found: list[Lamp] = []
    peaks: list[tuple[float, float]] = []  # brightest pixel of each lamp found
    for b in sorted(boxes, key=lambda b: -b[4]):
        if b[4] < cfg.lamp_min_score:
            continue
        x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2 = min(w, int(np.ceil(b[2])) + 1), min(h, int(np.ceil(b[3])) + 1)
        patch = y[y1:y2, x1:x2]
        if patch.size == 0 or int((patch >= cfg.spot_min_luminance).sum()) < cfg.lamp_core_min_px:
            continue
        r, c = np.unravel_index(int(np.argmax(patch)), patch.shape)
        labels, _ = ndimage.label(patch >= cfg.spot_min_luminance)
        core = labels == labels[r, c] if labels[r, c] else np.zeros_like(labels, dtype=bool)
        core[r, c] = True
        rows, cols = np.nonzero(core)
        u, v = float(x1 + cols.mean()), float(y1 + rows.mean())
        pu, pv = float(x1 + c), float(y1 + r)
        if all(
            np.hypot(u - k.u, v - k.v) > cfg.lamp_merge_px
            and np.hypot(pu - q[0], pv - q[1]) > cfg.lamp_merge_px
            for k, q in zip(found, peaks, strict=True)
        ):
            peaks.append((pu, pv))
            found.append(
                Lamp(
                    (b[0], b[1], b[2], b[3]), float(b[4]), u, v, float(patch[r, c]), int(core.sum())
                )
            )
    return found


def main(argv: list[str] | None = None) -> int:
    """Turn raw detector output into lit-lamp detections, in the format ``raasta.tunnel.evaluate`` scores."""
    from PIL import Image

    ap = argparse.ArgumentParser(prog="python -m raasta.tunnel.lamps")
    ap.add_argument(
        "--detections", type=Path, default=Path("data/raw/lamps/tunnels/detections_rfdetr.jsonl")
    )
    ap.add_argument("--images", type=Path, default=Path("data/raw/lamps/tunnels/images"))
    ap.add_argument(
        "--out", type=Path, default=Path("data/raw/lamps/tunnels/detections_rfdetr_lit.jsonl")
    )
    a = ap.parse_args(argv)
    cfg = TunnelConfig()
    n = 0
    with a.out.open("w", encoding="utf-8") as f:
        for line in a.detections.open(encoding="utf-8"):
            r = json.loads(line)
            rgb = np.asarray(Image.open(a.images / f"{r['id']}.jpg").convert("RGB"))
            lamps = lit_lamps(r["boxes"], rgb, cfg)
            n += len(lamps)
            f.write(json.dumps({"id": r["id"], "boxes": [[*k.box, k.score] for k in lamps]}) + "\n")
    print(f"{n} lit lamps written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def unlit_fittings(
    boxes: list[list[float]], rgb: np.ndarray, cfg: TunnelConfig, lit: list[Lamp]
) -> list[tuple[float, float, float, float, float]]:
    """Boxes the detector is fairly sure are fittings but that have no bright core: a lamp that is off, or something
    that looks like one (a sign, a fan). Shown for a person to judge; not counted as lamps out (``gaps`` does that).

    Kept: score at least ``lamp_min_score``, no lit lamp's centre inside, above the lower third of the frame, and
    smaller than 2 % of it (large boxes are walls, portals, poles)."""
    y = luminance(rgb)
    h, w = y.shape
    out: list[tuple[float, float, float, float, float]] = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        x1, y1, x2, y2, s = (float(v) for v in b[:5])
        if (
            s < cfg.lamp_min_score
            or (x2 - x1) * (y2 - y1) > 0.02 * w * h
            or (y1 + y2) / 2 > 0.67 * h
        ):
            continue
        if any(x1 - 4 <= k.u <= x2 + 4 and y1 - 4 <= k.v <= y2 + 4 for k in lit):
            continue
        patch = y[
            max(0, int(y1)) : min(h, int(np.ceil(y2)) + 1),
            max(0, int(x1)) : min(w, int(np.ceil(x2)) + 1),
        ]
        if patch.size == 0 or int((patch >= cfg.spot_min_luminance).sum()) >= cfg.lamp_core_min_px:
            continue
        if all(
            abs((x1 + x2) / 2 - (o[0] + o[2]) / 2) > (x2 - x1)
            or abs((y1 + y2) / 2 - (o[1] + o[3]) / 2) > (y2 - y1)
            for o in out
        ):
            out.append((x1, y1, x2, y2, s))
    return out
