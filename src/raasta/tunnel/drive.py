"""Lamps out along a whole drive through a tunnel, from many photos together.

One photo measures only its nearest few lamps precisely enough to tell a lamp out (``gaps``). Driving on, every lamp
passes through that zone in several photos, so a lamp out is seen missing in each of them, while a lit lamp that
the detector misses in one photo is seen lit in the next. Calls are therefore placed along the tunnel and counted.

Placing lamps along the tunnel. A lamp's ``x`` (cot alpha) is its distance ahead divided by the row's distance
``p`` from the camera. Between two consecutive photos the camera moves ``d`` metres (from their positions) and
every lamp's ``x`` falls by ``d / p``; the shift that best lines up the two photos' lamps gives ``p``. The median
over the drive is used, so a lamp's place is the photo's place plus ``x * p``.

A lamp is reported out when at least ``drive_min_calls`` photos call a lamp missing at the same place (within half
a spacing), and at least ``drive_min_share`` of the photos that measured that place did.

    python -m raasta.tunnel.drive --folder data/raw/lamps/drives/eidet

The folder holds ``drive.jsonl`` (one photo per line, in driving order: ``id``, ``lon``, ``lat``, ``camera``,
``focal``), ``images/<id>.jpg`` and the detector's ``detections_rfdetr.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from raasta.tunnel.config import TunnelConfig
from raasta.tunnel.gaps import RowGaps, Seen, image_gaps
from raasta.tunnel.lamps import Lamp, lit_lamps
from raasta.tunnel.lights import _glare_mask, luminance


@dataclass
class Photo:
    id: str
    at_m: float  # distance driven from the first photo
    lamps: list[Lamp]
    row: RowGaps | None  # the photo's main row (most lamps), if one was found
    reason: str = ""


@dataclass
class LampOut:
    at_m: float  # distance from the drive's first photo
    calls: int  # photos that called a lamp missing here
    measured_by: int  # photos whose judged stretch covered this place
    photos: list[str] = field(default_factory=list)
    pixels: list[tuple[float, float]] = field(
        default_factory=list
    )  # where it should be, in each calling photo


@dataclass
class DriveReport:
    photos: int
    usable: int
    p_m: float  # the row's distance from the camera
    spacing_m: float  # usual lamp spacing
    lamps_lit: int  # distinct lit lamps placed along the drive
    measured_m: float  # length of tunnel judged by at least one photo
    lamps_out: list[LampOut]
    suspects: list[LampOut]  # called missing, but not often enough to report
    notes: list[str] = field(default_factory=list)
    lamps_at: list[float] = field(
        default_factory=list
    )  # where each distinct lit lamp is placed (m)
    measured_spans: list[tuple[float, float]] = field(
        default_factory=list
    )  # stretches some photo judged (m)


def positions(drive: list[dict[str, Any]]) -> list[float]:
    """Distance driven at each photo, from consecutive positions (metres)."""
    out = [0.0]
    for a, b in pairwise(drive):
        lat = math.radians((a["lat"] + b["lat"]) / 2)
        dx = (b["lon"] - a["lon"]) * 111_320 * math.cos(lat)
        dy = (b["lat"] - a["lat"]) * 110_540
        out.append(out[-1] + math.hypot(dx, dy))
    return out


def analyse_photo(
    photo_id: str, at_m: float, rgb: np.ndarray, boxes: list[list[float]], camera: str, focal: float | None,
    cfg: TunnelConfig, luma: np.ndarray | None = None, drop: set[int] | None = None,
    vanish: np.ndarray | None = None,
) -> Photo:  # fmt: skip
    """Lit lamps and the main row of one photo. ``drop`` removes lamps by index (to simulate them out, together
    with a ``luma`` in which they are painted dark). ``vanish``: the drive's vanishing direction (``pooled_vanish``)."""
    h, w = rgb.shape[:2]
    lamps = lit_lamps(boxes, rgb, cfg)
    if drop:
        lamps = [k for i, k in enumerate(lamps) if i not in drop]
    seen = [Seen(k.u, k.v, k.sigma_px) for k in lamps]
    glare = _glare_mask(rgb, cfg)
    res = image_gaps(
        seen, camera, w, h, focal, cfg, glare, luminance(rgb) if luma is None else luma, vanish
    )
    if not res.usable:
        return Photo(photo_id, at_m, lamps, None, res.reason)
    return Photo(photo_id, at_m, lamps, max(res.rows, key=lambda r: len(r.lamps)))


def pooled_vanish(photos: list[Photo], window: int) -> list[np.ndarray | None]:
    """For each photo, the median vanishing direction of the rows of the photos within ``window`` either side: the
    camera is fixed to the car, so on a straight stretch it hardly changes. None where fewer than 3 rows."""
    dirs = [
        None if ph.row is None or ph.row.vanish is None else np.array(ph.row.vanish)
        for ph in photos
    ]
    out: list[np.ndarray | None] = []
    for k in range(len(photos)):
        near = [v for v in dirs[max(0, k - window) : k + window + 1] if v is not None]
        if len(near) < 3:
            out.append(None)
            continue
        m = np.median(np.array(near), axis=0)
        out.append(m / np.linalg.norm(m))
    return out


def analyse_drive(
    folder: Path, cfg: TunnelConfig, detections: str = "detections_rfdetr.jsonl"
) -> list[Photo]:
    """Every photo of a drive folder, in two passes: rows fitted freely, then again with the vanishing direction
    pooled from neighbouring photos."""
    from PIL import Image

    drive = [json.loads(line) for line in (folder / "drive.jsonl").open(encoding="utf-8")]
    dets = {
        (r := json.loads(line))["id"]: r["boxes"]
        for line in (folder / detections).open(encoding="utf-8")
    }
    at = positions(drive)

    def run(vanish: list[np.ndarray | None] | None) -> list[Photo]:
        out = []
        for k, (d, a) in enumerate(zip(drive, at, strict=True)):
            rgb = np.asarray(Image.open(folder / "images" / f"{d['id']}.jpg").convert("RGB"))
            v = None if vanish is None else vanish[k]
            out.append(analyse_photo(str(d["id"]), a, rgb, dets.get(d["id"], []), d["camera"], d.get("focal"), cfg,
                                     vanish=v))  # fmt: skip
        return out

    first = run(None)
    return run(pooled_vanish(first, cfg.drive_vanish_window))


def scale(photos: list[Photo], cfg: TunnelConfig) -> tuple[float, list[float]]:
    """The lamp spacing in metres: median over consecutive pairs of photos of the distance moved over the shift (in
    lamp spacings) that best lines up their lamps. Positions are counted in each photo's own spacings (``x``
    divided by the row's spacing), which a slightly wrong vanishing direction stretches far less than ``x`` itself.
    Assumes the camera moves less than one lamp spacing between photos. Also returns every pair's estimate."""
    est = []
    for a, b in pairwise(photos):
        if a.row is None or b.row is None:
            continue
        moved = b.at_m - a.at_m
        if moved < cfg.drive_min_move_m or not np.isfinite(a.row.judged_to):
            continue
        ua = np.array([x for x in a.row.x if x <= a.row.judged_to]) / a.row.spacing
        ub = np.array(b.row.x) / b.row.spacing
        if len(ua) < 2 or len(ub) < 2:
            continue
        shifts = np.linspace(0.01, 0.95, 200)
        cost = [
            np.minimum(np.abs((ua - t)[:, None] - ub[None, :]).min(axis=1), 0.5).sum()
            for t in shifts
        ]
        est.append(moved / float(shifts[int(np.argmin(cost))]))
    return (float(np.median(est)) if est else float("nan")), est


def _cluster(values: list[float], tol: float) -> list[list[int]]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    groups: list[list[int]] = []
    for i in order:
        if groups and values[i] - values[groups[-1][-1]] <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def combine(photos: list[Photo], cfg: TunnelConfig) -> DriveReport:
    """Lamps out along the drive, from the photos' rows."""
    spacing, est = scale(photos, cfg)
    usable = [ph for ph in photos if ph.row is not None]
    notes = []
    if not np.isfinite(spacing) or not usable:
        return DriveReport(
            len(photos),
            len(usable),
            float("nan"),
            spacing,
            0,
            0.0,
            [],
            [],
            ["no scale: too few rows"],
        )
    spread = float(np.subtract(*np.percentile(est, [75, 25]))) / spacing
    if spread > 0.5:
        notes.append(
            f"the lamp spacing varies a lot between photo pairs (spread {spread:.0%}): positions are rough"
        )
    p = spacing / float(np.median([ph.row.spacing for ph in usable if ph.row]))

    def place(ph: Photo, x: float) -> float:
        assert ph.row is not None
        return ph.at_m + x / ph.row.spacing * spacing

    covered: list[tuple[float, float]] = []  # what each photo measured
    lit: list[float] = []
    calls: list[tuple[float, str, tuple[float, float]]] = []  # what each photo called
    for ph in usable:
        r = ph.row
        assert r is not None
        if not np.isfinite(r.judged_to):
            continue
        covered.append((place(ph, r.x[0]), place(ph, r.judged_to)))
        lit.extend(place(ph, x) for x in r.x if x <= r.judged_to)
        calls.extend(
            (place(ph, x), ph.id, px) for x, px in zip(r.x_missing, r.missing_at, strict=True)
        )
    # distinct lit lamps: positions put in slots of one spacing, aligned on the positions' common phase
    phase = (
        float(np.angle(np.mean(np.exp(2j * np.pi * np.array(lit) / spacing))))
        / (2 * np.pi)
        * spacing
    )
    slots = sorted({round((v - phase) / spacing) for v in lit})
    lamps_lit = len(slots)
    measured, end = 0.0, -np.inf
    spans: list[tuple[float, float]] = []
    for a, b in sorted(covered):
        measured += max(0.0, b - max(a, end))
        if spans and a <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], b))
        else:
            spans.append((a, b))
        end = max(end, b)
    out: list[LampOut] = []
    suspects: list[LampOut] = []
    for g in _cluster([c[0] for c in calls], cfg.drive_merge * spacing):
        at = float(np.median([calls[i][0] for i in g]))
        who = sorted({calls[i][1] for i in g})
        by = sum(1 for a, b in covered if a <= at <= b)
        item = LampOut(at, len(who), max(by, len(who)), who, [calls[i][2] for i in g])
        ok = (
            item.calls >= cfg.drive_min_calls
            and item.calls >= cfg.drive_min_share * item.measured_by
        )
        (out if ok else suspects).append(item)
    return DriveReport(
        len(photos), len(usable), p, spacing, lamps_lit, measured, out, suspects, notes,
        [round(phase + k * spacing, 2) for k in slots], [(round(a, 1), round(b, 1)) for a, b in spans],
    )  # fmt: skip


def switch_off_test(
    folder: Path, cfg: TunnelConfig, n_targets: int = 15, seed: int = 3
) -> dict[str, Any]:
    """Switch real lamps off along a drive and check that the drive report finds them, and nothing else.

    For each target (a place where at least 3 photos saw a lit lamp, spread along the drive), the lamp is found in
    every photo whose row has a lamp within half a spacing of that place (the nearest one), taken out, and its
    bright core painted with the wall around it. Photos whose row did not have the lamp keep it lit, so the test
    is, if anything, pessimistic."""
    from PIL import Image

    drive = [json.loads(line) for line in (folder / "drive.jsonl").open(encoding="utf-8")]
    dets = {
        (r := json.loads(line))["id"]: r["boxes"]
        for line in (folder / "detections_rfdetr.jsonl").open()
    }
    first: list[Photo] = []
    for d, a in zip(drive, positions(drive), strict=True):
        rgb = np.asarray(Image.open(folder / "images" / f"{d['id']}.jpg").convert("RGB"))
        first.append(
            analyse_photo(
                str(d["id"]), a, rgb, dets.get(d["id"], []), d["camera"], d.get("focal"), cfg
            )
        )
    vanish = pooled_vanish(first, cfg.drive_vanish_window)
    base = analyse_drive(folder, cfg)
    spacing, _ = scale(base, cfg)

    def place(ph: Photo, x: float) -> float:
        assert ph.row is not None
        return ph.at_m + x / ph.row.spacing * spacing

    seen_at = np.sort(np.array([
        place(ph, x) for ph in base if ph.row is not None and np.isfinite(ph.row.judged_to)
        for x in ph.row.x if x <= ph.row.judged_to
    ]))  # fmt: skip
    candidates: list[float] = []
    for v in seen_at:
        if (np.abs(seen_at - v) < 0.3 * spacing).sum() >= 3 and all(
            abs(v - c) > 3 * spacing for c in candidates
        ):
            candidates.append(float(v))
    rng = np.random.default_rng(seed)
    targets = sorted(
        rng.choice(candidates, size=min(n_targets, len(candidates)), replace=False).tolist()
    )
    results = []
    for t in targets:
        photos = list(base)
        touched = 0
        for k, ph in enumerate(base):
            if ph.row is None:
                continue
            gap = [abs(place(ph, x) - t) for x in ph.row.x]
            j = int(np.argmin(gap))
            if gap[j] >= 0.5 * spacing:
                continue
            hit = {ph.row.lamps[j]}
            rgb = np.asarray(Image.open(folder / "images" / f"{ph.id}.jpg").convert("RGB"))
            luma = luminance(rgb).copy()
            yy, xx = np.mgrid[0 : luma.shape[0], 0 : luma.shape[1]]
            for i in hit:
                lamp = ph.lamps[i]
                rad = max(6.0, 2.5 * float(np.sqrt(lamp.core_px)))
                dist = np.hypot(xx - lamp.u, yy - lamp.v)
                luma[dist <= rad] = np.median(luma[(dist > 1.5 * rad) & (dist <= 2.5 * rad)])
            d = drive[k]
            photos[k] = analyse_photo(ph.id, ph.at_m, rgb, dets.get(ph.id, []), d["camera"], d.get("focal"), cfg,
                                      luma, hit, vanish[k])  # fmt: skip
            touched += 1
        rep = combine(photos, cfg)
        hits = [lo for lo in rep.lamps_out if abs(lo.at_m - t) < 0.5 * spacing]
        results.append({
            "at_m": round(t, 1), "photos_switched_off_in": touched, "found": bool(hits),
            "missing_in": hits[0].calls if hits else 0, "measured_by": hits[0].measured_by if hits else 0,
            "others_reported": len(rep.lamps_out) - len(hits),
        })  # fmt: skip
    return {
        "targets": len(results),
        "found": sum(r["found"] for r in results),
        "others": sum(r["others_reported"] for r in results),
        "lamps": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m raasta.tunnel.drive")
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--detections", default="detections_rfdetr.jsonl")
    ap.add_argument("--out", type=Path, default=None, help="default: <folder>/lamps_out.json")
    a = ap.parse_args(argv)
    cfg = TunnelConfig()
    photos = analyse_drive(a.folder, cfg, a.detections)
    rep = combine(photos, cfg)
    out = a.out or a.folder / "lamps_out.json"
    out.write_text(json.dumps(asdict(rep), indent=1), encoding="utf-8")
    print(
        f"{rep.photos} photos, {rep.usable} with a row; lamp spacing {rep.spacing_m:.1f} m; {rep.lamps_lit} lit lamps "
        f"placed; {rep.measured_m:.0f} m of tunnel judged; {len(rep.lamps_out)} lamps out, {len(rep.suspects)} "
        f"single-photo suspects"
    )
    for lo in rep.lamps_out:
        print(
            f"  lamp out at {lo.at_m:.0f} m: missing in {lo.calls} of {lo.measured_by} photos that measured it"
        )
    for n in rep.notes:
        print("  note:", n)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
