"""Train the lamp detector and run it on tunnel images. Runs on a GPU machine (written for an RTX 5060).

RF-DETR Small (Apache-2.0, ``rfdetr`` package; the Plus models under PML 1.0 are not used) is fine-tuned on the Open
Images lamp boxes made by ``python -m raasta.tunnel.dataset openimages`` (one class: lamp). Tunnel lamps are small in a
2048 px frame, so detection runs on overlapping tiles of the upper part of each image at the model's own resolution.

Setup (once; the RTX 50 series needs a PyTorch build for CUDA 12.8 or newer)::

    uv venv .venv-gpu && .venv-gpu\\Scripts\\activate
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    uv pip install "rfdetr[train]==1.11.2"

Train (about 5,000 images; roughly an hour at 30 epochs on an 8 GB card)::

    python notebooks/gpu/tunnel_lamps.py train --data data/raw/lamps/openimages/coco --out data/weights/lamps

Detect on the tunnel test images, writing one JSON line per image with boxes in that image's pixels::

    python notebooks/gpu/tunnel_lamps.py detect --weights data/weights/lamps/checkpoint_best_total.pth \\
        --images data/raw/lamps/tunnels/images --out data/raw/lamps/tunnels/detections_rfdetr.jsonl

Then score it on the CPU machine: ``python -m raasta.tunnel.evaluate``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WEIGHTS = Path("data/weights/lamps")


def train(
    data: Path,
    out: Path,
    epochs: int,
    batch: int,
    accum: int,
    lr: float,
    resume: Path | None = None,
) -> None:
    from rfdetr import RFDETRSmall

    model = RFDETRSmall()
    model.train(
        dataset_dir=str(data),
        output_dir=str(out),
        epochs=epochs,
        batch_size=batch,
        grad_accum_steps=accum,
        lr=lr,
        early_stopping=True,
        resume=str(resume) if resume else None,
        class_names=["lamp"],
    )


def tiles(width: int, height: int, side: int, top_share: float) -> list[tuple[int, int]]:
    """Top-left corners of square tiles covering the upper ``top_share`` of the image, overlapping by a quarter."""
    step = max(1, side * 3 // 4)
    band = max(side, int(height * top_share))

    def starts(length: int) -> list[int]:
        s = list(range(0, max(1, length - side) + 1, step))
        if s[-1] + side < length:
            s.append(length - side)
        return s

    return [(x, y) for y in starts(min(band, height)) for x in starts(width)]


def _nms(boxes: list[list[float]], iou_max: float = 0.5) -> list[list[float]]:
    kept: list[list[float]] = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if all(_iou(b, k) < iou_max for k in kept):
            kept.append(b)
    return kept


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def detect(
    weights: Path, images: Path, out: Path, threshold: float, side: int, top_share: float
) -> None:
    from PIL import Image
    from rfdetr import RFDETRSmall

    model = RFDETRSmall(pretrain_weights=str(weights), num_classes=1)
    paths = sorted(images.glob("*.jpg"))
    with out.open("w", encoding="utf-8") as f:
        for n, p in enumerate(paths, 1):
            img = Image.open(p).convert("RGB")
            w, h = img.size
            corners = tiles(w, h, side, top_share)
            crops = [img.crop((x, y, x + side, y + side)) for x, y in corners]
            found: list[list[float]] = []
            for (x0, y0), det in zip(
                corners, model.predict(crops, threshold=threshold), strict=True
            ):
                for (x1, y1, x2, y2), s in zip(
                    det.xyxy.tolist(), det.confidence.tolist(), strict=True
                ):
                    found.append([x1 + x0, y1 + y0, x2 + x0, y2 + y0, float(s)])
            boxes = _nms(found)
            f.write(
                json.dumps(
                    {
                        "id": p.stem,
                        "width": w,
                        "height": h,
                        "boxes": [[round(v, 1) for v in b[:4]] + [round(b[4], 4)] for b in boxes],
                    }
                )
                + "\n"
            )
            print(f"{n}/{len(paths)} {p.stem}: {len(boxes)} lamps", flush=True)


def main() -> None:
    # RF-DETR prints its result tables with box-drawing characters, which the default Windows console encoding
    # (cp1252) can't write; training would crash at the end of the first epoch.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, default=Path("data/raw/lamps/openimages/coco"))
    t.add_argument("--out", type=Path, default=Path("data/weights/lamps"))
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument(
        "--resume", type=Path, help="continue a stopped run, e.g. data/weights/lamps/last.ckpt"
    )
    d = sub.add_parser("detect")
    d.add_argument(
        "--weights",
        type=Path,
        help="default: checkpoint_best_total.pth in data/weights/lamps, or checkpoint_best_ema.pth when training "
        "was stopped early (the total file is only written when training ends by itself)",
    )
    d.add_argument("--images", type=Path, default=Path("data/raw/lamps/tunnels/images"))
    d.add_argument(
        "--out", type=Path, default=Path("data/raw/lamps/tunnels/detections_rfdetr.jsonl")
    )
    d.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="low on purpose: the evaluation sweeps thresholds",
    )
    d.add_argument("--tile", type=int, default=512)
    d.add_argument(
        "--top-share",
        type=float,
        default=0.65,
        help="share of the image height searched, from the top",
    )
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.data, a.out, a.epochs, a.batch, a.accum, a.lr, a.resume)
    else:
        weights = a.weights or next(
            (
                p
                for p in (
                    WEIGHTS / "checkpoint_best_total.pth",
                    WEIGHTS / "checkpoint_best_ema.pth",
                )
                if p.exists()
            ),
            WEIGHTS / "checkpoint_best_total.pth",
        )
        detect(weights, a.images, a.out, a.threshold, a.tile, a.top_share)


if __name__ == "__main__":
    main()
