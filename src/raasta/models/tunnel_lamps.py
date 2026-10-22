"""Tunnel lamps in an uploaded photo or video, with the lamp detector exported to ONNX (RF-DETR Small, Apache-2.0).

The API never imports this module; it runs it as a separate process and reads the JSON it writes:

    python -m raasta.models.tunnel_lamps photo IN.jpg OUT_DIR WEIGHTS.onnx [--hfov 90]
    python -m raasta.models.tunnel_lamps video IN.mp4 OUT_DIR WEIGHTS.onnx [--speed-kmh 60] [--hfov 90]

Photos and video frames are scaled to 2048 px wide (the size the detector was checked at) and searched in 512 px
tiles over the upper 65 % of the frame, where lamps are. The lamps then go through ``raasta.tunnel``: lit-lamp
checks, rows and missing lamps in each frame, and for a video the whole-drive check (``raasta.tunnel.drive``).

Camera: a 2:1 frame is a 360° image. Otherwise the focal length comes from the photo's EXIF (35 mm equivalent) or
from the horizontal field of view given. A wrong focal length does not move a missing lamp: on a pinhole image the
lamps' evenly spaced values stay evenly spaced (only the scale changes); strong lens distortion bends rows, which
are then not judged.

Positions in a video: GPS is usually lost inside a tunnel, so frames are placed by the video's time at an assumed
average speed. A lamp out is reported by its time in the video (exact) and its distance into the video (as exact as
the speed).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WIDTH = 2048
TILE = 512
TOP_SHARE = 0.65
MIN_SCORE = 0.1  # boxes kept for the lit-lamp checks, which apply their own threshold
STEP_M = (
    3.5  # a video frame every this many metres (the Eidet drive that the drive check was tested on)
)
MAX_FRAMES = 600


def _status(path: Path | None, **st: Any) -> None:
    if path is not None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st), encoding="utf-8")
        tmp.replace(path)


def load_detector(weights: Path) -> Any:
    from raasta.models.rfdetr_onnx import RfdetrOnnxDetector

    return RfdetrOnnxDetector(
        "lamps", weights, ["lamp"], "lamps_rfdetr_s", default_conf=MIN_SCORE, max_det=300
    )


def tiles(width: int, height: int) -> list[tuple[int, int]]:
    """Top-left corners of square tiles over the upper part of the frame, overlapping by a quarter."""
    step = TILE * 3 // 4
    band = max(TILE, int(height * TOP_SHARE))

    def starts(length: int) -> list[int]:
        s = list(range(0, max(1, length - TILE) + 1, step))
        if s[-1] + TILE < length:
            s.append(length - TILE)
        return s

    return [(x, y) for y in starts(min(band, height)) for x in starts(width)]


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def detect(detector: Any, bgr: np.ndarray) -> list[list[float]]:
    """``[x1, y1, x2, y2, score]`` lamp boxes in the frame's pixels: tiles, then overlapping duplicates removed."""
    h, w = bgr.shape[:2]
    found: list[list[float]] = []
    for x0, y0 in tiles(w, h):
        crop = np.ascontiguousarray(bgr[y0 : y0 + TILE, x0 : x0 + TILE])
        if crop.shape[0] < TILE or crop.shape[1] < TILE:
            pad = np.zeros((TILE, TILE, 3), dtype=np.uint8)
            pad[: crop.shape[0], : crop.shape[1]] = crop
            crop = pad
        for d in detector.predict_arrays([crop], ["t"], {"lamp": MIN_SCORE})[0]:
            x1, y1, x2, y2 = d.box_xyxy
            found.append([x1 + x0, y1 + y0, x2 + x0, y2 + y0, float(d.score)])
    kept: list[list[float]] = []
    for b in sorted(found, key=lambda b: -b[4]):
        if all(_iou(b, k) < 0.5 for k in kept):
            kept.append(b)
    return [[round(v, 1) for v in b[:4]] + [round(b[4], 4)] for b in kept]


def normalise(bgr: np.ndarray) -> np.ndarray:
    """The frame scaled to ``WIDTH`` pixels wide."""
    import cv2

    h, w = bgr.shape[:2]
    if w == WIDTH:
        return bgr
    interp = cv2.INTER_AREA if w > WIDTH else cv2.INTER_LINEAR
    return cv2.resize(bgr, (WIDTH, round(h * WIDTH / w)), interpolation=interp)


def camera(
    width: int, height: int, focal35: float | None, hfov_deg: float
) -> tuple[str, float | None, str]:
    """Camera kind, focal length relative to the larger side, and where it came from."""
    if abs(width / height - 2.0) < 0.05:
        return "spherical", None, "360° image (2:1)"
    if focal35:
        return "perspective", round(focal35 / 36.0, 4), "the photo's EXIF (35 mm equivalent)"
    return (
        "perspective",
        round(0.5 / math.tan(math.radians(hfov_deg) / 2), 4),
        f"assumed {hfov_deg:g}° field of view",
    )


def _exif_focal35(path: Path) -> float | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            exif = im.getexif()
            v = exif.get_ifd(0x8769).get(0xA405) or exif.get(0xA405)  # FocalLengthIn35mmFilm
            return float(v) if v else None
    except Exception:
        return None


def layers(
    lamps: list[Any], unlit: list[Any], rows: list[Any], scale: float = 1.0
) -> dict[str, Any]:
    """What the page draws over a frame, in that frame's pixels times ``scale``: lit lamps, fittings seen but not
    lit, each row of lamps near to far, and where missing lamps should be."""

    def r(v: float) -> float:
        return round(float(v) * scale, 1)

    return {
        "lit": [[r(k.box[0]), r(k.box[1]), r(k.box[2]), r(k.box[3]), round(k.score, 3)] for k in lamps],
        "unlit": [[r(b[0]), r(b[1]), r(b[2]), r(b[3]), round(b[4], 3)] for b in unlit],
        "rows": [[[r(lamps[i].u), r(lamps[i].v)] for i in row.lamps] for row in rows],
        "missing": [[r(u), r(v)] for row in rows for u, v in row.missing_at
                    if math.isfinite(u) and math.isfinite(v)],
    }  # fmt: skip


def photo(path: Path, out_dir: Path, weights: Path, hfov_deg: float = 90.0) -> dict[str, Any]:
    """Lamps lit, fittings not lit, rows and the lamps missing from them, in one photo."""
    import cv2

    from raasta.tunnel.config import TunnelConfig
    from raasta.tunnel.gaps import Seen, image_gaps
    from raasta.tunnel.lamps import lit_lamps, unlit_fittings
    from raasta.tunnel.lights import _glare_mask, luminance

    raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError("not a readable image")
    bgr = normalise(raw)
    h, w = bgr.shape[:2]
    kind, focal, source = camera(w, h, _exif_focal35(path), hfov_deg)
    cfg = TunnelConfig()
    boxes = detect(load_detector(weights), bgr)
    rgb = bgr[:, :, ::-1]
    lamps = lit_lamps(boxes, rgb, cfg)
    unlit = unlit_fittings(boxes, rgb, cfg, lamps)
    res = image_gaps([Seen(k.u, k.v, k.sigma_px) for k in lamps], kind, w, h, focal, cfg, _glare_mask(rgb, cfg),
                     luminance(rgb))  # fmt: skip
    missing = [px for r in res.rows for px in r.missing_at]
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "image.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    result = {
        "width": w, "height": h, "camera": kind, "focal": focal, "focal_source": source,
        "boxes_from_detector": len(boxes), "lit_lamps": len(lamps), "unlit_fittings": len(unlit),
        "rows": [{"lamps": len(r.lamps), "judged_steps": r.judged, "missing": sum(n for _, _, n in r.gaps)} for r in res.rows],
        "missing_lamps": len(missing), "row_found": res.usable, "why_no_row": res.reason,
        "layers": layers(lamps, unlit, res.rows),
    }  # fmt: skip
    (out_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def video(
    path: Path, out_dir: Path, weights: Path, speed_kmh: float = 60.0, hfov_deg: float = 90.0,
    status: Path | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Lamps out along the drive in a video: frames every ``STEP_M`` metres at ``speed_kmh``, then the drive check.
    Every analysed frame is kept at 1024 px with its layers, for the page's frame viewer."""
    import cv2

    from raasta.tunnel.config import TunnelConfig
    from raasta.tunnel.drive import analyse_drive, combine
    from raasta.tunnel.lamps import lit_lamps, unlit_fittings

    t0 = time.time()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("not a readable video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    speed = speed_kmh / 3.6
    every_s = STEP_M / speed
    total = max(1, min(MAX_FRAMES, int(n_total / fps / every_s) + 1))
    work = out_dir / "frames"
    shutil.rmtree(work, ignore_errors=True)
    (work / "images").mkdir(parents=True)
    detector = load_detector(weights)
    cfg = TunnelConfig()
    drive: list[dict[str, Any]] = []
    dets: list[dict[str, Any]] = []
    unlit: dict[str, list[tuple[float, float, float, float, float]]] = {}
    next_t, k = 0.0, 0
    _status(status, state="running", step="reading and detecting", done=0, total=total, started=t0)
    while len(drive) < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        t = k / fps
        k += 1
        if t + 1e-9 < next_t:
            continue
        next_t += every_s
        bgr = normalise(frame)
        h, w = bgr.shape[:2]
        kind, focal, _ = camera(w, h, None, hfov_deg)
        fid = f"f{len(drive):04d}"
        cv2.imwrite(str(work / "images" / f"{fid}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        small = cv2.resize(bgr, (1024, round(h * 1024 / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"frame_{fid}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        boxes = detect(detector, bgr)
        unlit[fid] = unlit_fittings(
            boxes, bgr[:, :, ::-1], cfg, lit_lamps(boxes, bgr[:, :, ::-1], cfg)
        )
        drive.append(
            {
                "id": fid,
                "t": round(t, 3),
                "lat": 0.0,
                "lon": t * speed / 111_320.0,
                "camera": kind,
                "focal": focal,
            }
        )
        dets.append({"id": fid, "boxes": boxes})
        if len(drive) % 5 == 0:
            _status(
                status,
                state="running",
                step="reading and detecting",
                done=len(drive),
                total=total,
                started=t0,
            )
    cap.release()
    if len(drive) < 5:
        raise ValueError("the video is too short: fewer than 5 frames at this speed")
    (work / "drive.jsonl").write_text(
        "".join(json.dumps(d) + "\n" for d in drive), encoding="utf-8"
    )
    (work / "detections_rfdetr.jsonl").write_text(
        "".join(json.dumps(d) + "\n" for d in dets), encoding="utf-8"
    )
    _status(
        status,
        state="running",
        step="checking rows of lamps along the drive",
        done=len(drive),
        total=len(drive),
        started=t0,
    )
    photos = analyse_drive(work, cfg)
    rep = combine(photos, cfg)
    by_id = {d["id"]: d for d in drive}
    scale = 1024 / WIDTH
    frames = []
    for ph in photos:
        frames.append({"id": ph.id, "file": f"frame_{ph.id}.jpg", "t": by_id[ph.id]["t"], "at_m": round(ph.at_m, 1),
                       **layers(ph.lamps, unlit.get(ph.id, []), [ph.row] if ph.row is not None else [], scale)})  # fmt: skip

    def when(lo: Any) -> float:
        return float(np.median([by_id[p]["t"] for p in lo.photos]))

    result = {
        "frames": rep.photos, "frames_with_a_row": rep.usable, "seconds": round(drive[-1]["t"], 1),
        "speed_kmh": speed_kmh, "metres": round(drive[-1]["t"] * speed),
        "spacing_m": round(rep.spacing_m, 2) if math.isfinite(rep.spacing_m) else None,
        "lamps_lit": rep.lamps_lit, "measured_m": round(rep.measured_m),
        "lamps_out": [{"at_m": round(lo.at_m, 1), "at_s": round(lo.at_m / speed, 1), "near_frame_s": round(when(lo), 1),
                       "missing_in": lo.calls, "measured_by": lo.measured_by, "frames": lo.photos} for lo in rep.lamps_out],
        "suspects": [{"at_m": round(lo.at_m, 1), "frames": lo.photos} for lo in rep.suspects],
        "single_frame_calls_set_aside": len(rep.suspects), "notes": rep.notes,
        "lamps_at": rep.lamps_at, "measured_spans": rep.measured_spans, "frame_list": frames,
        "frame_width": 1024, "seconds_taken": round(time.time() - t0),
    }  # fmt: skip
    (out_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m raasta.models.tunnel_lamps")
    ap.add_argument("kind", choices=["photo", "video"])
    ap.add_argument("input", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--hfov", type=float, default=90.0)
    ap.add_argument("--speed-kmh", type=float, default=60.0)
    ap.add_argument("--status", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        if a.kind == "photo":
            r = photo(a.input, a.out_dir, a.weights, a.hfov)
        else:
            r = video(a.input, a.out_dir, a.weights, a.speed_kmh, a.hfov, a.status)
    except Exception as e:
        _status(a.status, state="failed", error=str(e))
        print(json.dumps({"error": str(e)}))
        return 1
    _status(a.status, state="done")
    print(
        json.dumps(
            {
                k: v
                for k, v in r.items()
                if k not in ("layers", "lamps_at", "measured_spans", "frame_list")
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
