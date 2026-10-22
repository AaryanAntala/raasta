"""Score lamp detections against lamps marked by hand on the tunnel test images.

Hand labels (``labels.json``) mark each lamp by one point at the centre of its fixture, with whether it was lit, and
mark ``ignore`` rectangles where lamps can't be told apart (far down the tunnel, where they merge into one line).
A point is easier to mark and to check than a box, and a tunnel audit needs each lamp found and judged lit or dead,
not its outline.

A detection box finds a lamp when the lamp's point lies inside the box (grown by a few pixels for small boxes).
Each point is found at most once and each box finds at most one point, highest score first; a second box on a lamp
already found counts as a false alarm. Unmatched boxes centred in an ignore rectangle are left out of the count.
Unlit marks are not scored unless asked (see ``read_labels``).

Detections come as JSON lines ``{"id", "boxes": [[x1, y1, x2, y2, score], ...]}`` in the image's pixels, from any
method: the trained detector, OWLv2, Mapillary's own street-light boxes, or the bright-spot finder.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Marked:
    """Hand labels of one image."""

    lamps: list[tuple[float, float, bool]]  # (x, y, lit)
    ignore: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class Score:
    found: int  # lamps found
    lamps: int  # lamps marked
    alarms: int  # boxes that found no lamp
    found_lit: int
    lit: int

    @property
    def recall(self) -> float:
        return self.found / self.lamps if self.lamps else float("nan")

    @property
    def precision(self) -> float:
        boxes = self.found + self.alarms
        return self.found / boxes if boxes else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r > 0 else 0.0

    def __add__(self, o: Score) -> Score:
        return Score(self.found + o.found, self.lamps + o.lamps, self.alarms + o.alarms,
                     self.found_lit + o.found_lit, self.lit + o.lit)  # fmt: skip


def _inside(x: float, y: float, b: list[float], pad: float) -> bool:
    grow = max(pad, 0.15 * max(b[2] - b[0], b[3] - b[1]))
    return b[0] - grow <= x <= b[2] + grow and b[1] - grow <= y <= b[3] + grow


def match(boxes: list[list[float]], marked: Marked, threshold: float, pad: float = 4.0) -> Score:
    """Count found lamps and false alarms for one image, keeping boxes scoring at least ``threshold``."""
    kept = sorted(
        (b for b in boxes if (b[4] if len(b) > 4 else 1.0) >= threshold),
        key=lambda b: -(b[4] if len(b) > 4 else 1.0),
    )
    taken = [False] * len(marked.lamps)
    alarms = 0
    for b in kept:
        best, best_d = -1, np.inf
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for i, (x, y, _) in enumerate(marked.lamps):
            if not taken[i] and _inside(x, y, b, pad):
                d = (x - cx) ** 2 + (y - cy) ** 2
                if d < best_d:
                    best, best_d = i, d
        if best >= 0:
            taken[best] = True
        elif not any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in marked.ignore):
            alarms += 1
    lit = [i for i, (_, _, on) in enumerate(marked.lamps) if on]
    return Score(sum(taken), len(marked.lamps), alarms, sum(taken[i] for i in lit), len(lit))


def read_labels(
    path: Path, score_unlit: bool = False, unlit_radius: float = 20.0
) -> dict[str, Marked]:
    """``labels.json``: ``{image_id: {"lamps": [[x, y, "lit"|"unlit"], ...], "ignore": [[x1, y1, x2, y2], ...]}}``.

    Unlit lamps are hard to see in a dark tunnel and their marks are unsure, so by default each becomes a small
    ignore area: a box on one is neither a hit nor a false alarm. Unlit lamps are found as gaps in a row instead."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        if k.startswith("_"):
            continue
        lamps = [(float(x), float(y), state == "lit") for x, y, state in v.get("lamps", [])]
        ignore = [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in v.get("ignore", [])]
        if not score_unlit:
            r = unlit_radius
            ignore += [(x - r, y - r, x + r, y + r) for x, y, lit in lamps if not lit]
            lamps = [m for m in lamps if m[2]]
        out[k] = Marked(lamps, ignore)
    return out


def read_detections(path: Path) -> dict[str, list[list[float]]]:
    return {
        (r := json.loads(line))["id"]: r["boxes"]
        for line in path.open(encoding="utf-8")
        if line.strip()
    }


def evaluate(
    detections: dict[str, list[list[float]]],
    labels: dict[str, Marked],
    groups: dict[str, str],
    thresholds: list[float],
) -> dict[str, Any]:
    """Scores at each threshold over all labelled images, and per group (tunnel) at the best threshold by F1."""
    ids = sorted(labels)
    sweep = []
    for t in thresholds:
        total = sum((match(detections.get(i, []), labels[i], t) for i in ids), Score(0, 0, 0, 0, 0))
        sweep.append((t, total))
    best_t, best = max(sweep, key=lambda s: s[1].f1)
    by_group: dict[str, Score] = {}
    for i in ids:
        g = groups.get(i, "?")
        by_group[g] = by_group.get(g, Score(0, 0, 0, 0, 0)) + match(
            detections.get(i, []), labels[i], best_t
        )
    missing = [i for i in ids if i not in detections]
    return {"images": len(ids), "missing_detections": missing, "sweep": sweep, "best_threshold": best_t, "best": best,
            "by_group": by_group}  # fmt: skip


def _row(name: str, s: Score) -> str:
    return (f"| {name} | {s.lamps} | {s.found} | {s.alarms} | {s.recall:.2f} | {s.precision:.2f} | {s.f1:.2f} | "
            f"{s.found_lit}/{s.lit} |")  # fmt: skip


def report(result: dict[str, Any], method: str) -> str:
    head = "| | lamps | found | false alarms | recall | precision | F1 | lit lamps found |\n|---|---|---|---|---|---|---|---|"
    lines = [f"## {method}", "", f"{result['images']} images marked by hand.", ""]
    if result["missing_detections"]:
        lines += [
            f"No detections file entry for {len(result['missing_detections'])} images (counted as nothing found).",
            "",
        ]
    lines += ["By score threshold:", "", head]
    lines += [_row(f"score >= {t:g}", s) for t, s in result["sweep"]]
    lines += [
        "",
        f"Per tunnel at score >= {result['best_threshold']:g} (the best F1 overall):",
        "",
        head,
    ]
    lines += [_row(g, s) for g, s in sorted(result["by_group"].items())]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m raasta.tunnel.evaluate")
    ap.add_argument(
        "detections", type=Path, nargs="+", help="JSON lines of boxes, one file per method"
    )
    ap.add_argument("--labels", type=Path, default=Path("data/raw/lamps/tunnels/labels.json"))
    ap.add_argument(
        "--index", type=Path, default=Path("data/raw/lamps/tunnels/tunnel_images.jsonl")
    )
    ap.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7")
    ap.add_argument("--score-unlit", action="store_true", help="count unlit marks as lamps to find")
    a = ap.parse_args(argv)
    labels = read_labels(a.labels, score_unlit=a.score_unlit)
    groups = (
        {(r := json.loads(line))["id"]: r["tunnel"] for line in a.index.open(encoding="utf-8")}
        if a.index.exists()
        else {}
    )
    thresholds = [float(t) for t in a.thresholds.split(",")]
    for path in a.detections:
        print(report(evaluate(read_detections(path), labels, groups, thresholds), path.stem))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
