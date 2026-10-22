"""Synthetic sign-type crops from Indian road-sign drawings (commercial rebuild plan).

Mapillary's mapped signs give few crops of the rarer IRC sign types (hairpin, reverse bend, level crossing ...). The
drawings of Indian road signs on Wikimedia Commons fill the gap: each is pasted onto a real road frame and cut out
the way the app cuts a detected sign (``models.crops.square_crop``), so the label is known by construction.

- ``fetch_templates``: the current (non-historic) Indian sign drawings, rendered by Wikimedia as PNG, with their
  licence and description. Only public-domain and CC0 files are kept; a file whose description does not name a sign
  type in ``TYPE_RULES`` is skipped. ``templates.json`` records title, licence, source page and type of each file.
- ``render``: ``per_type`` crops per type into ``<out>/train/<type>/``, each a template scaled, rotated, warped in
  perspective, relit, blurred, given sensor noise and JPEG artefacts, on a random patch of a background frame.
  Synthetic crops are training data only; validation and test stay real Mapillary crops.
"""

from __future__ import annotations

import io
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "RaastaDatasetBuilder/1.0 (https://github.com/AaryanAntala/raasta)"  # Wikimedia robot policy
)
ROOT = "Category:SVG road signs in India"
EXTRA_CATEGORIES = (
    "Category:Diagrams of warning road signs of India",
)  # PNG drawings, e.g. the curve signs
#: IRC:67 Part II numbers whose Commons description names no sign (checked on the drawings, 2026-10-22)
IRC_NUMBERS = {
    "Indian Road Sign II-1.svg": "curve_left",
    "Indian Road Sign II-2.svg": "curve_right",
}
SKIP_CATEGORIES = ("historic", "route signs")
FREE_LICENCES = ("public domain", "cc0", "pd")
SEED = 0
#: (pattern on the lower-cased title and description, IRC sign type), first match wins
TYPE_RULES: tuple[tuple[str, str], ...] = (
    (r"no through", "informatory"),
    (r"minimum speed", "other_regulatory"),
    (r"hair ?pin", "hairpin"),
    (r"reverse (bend|curve)", "reverse_bend"),
    (r"series of bends|winding road|zig ?zag", "series_of_bends"),
    (r"(right[- ]hand|right) (curve|bend)", "curve_right"),
    (r"(left[- ]hand|left) (curve|bend)", "curve_left"),
    (r"chevron", "chevron"),
    (r"school|children", "school_ahead"),
    (r"side road", "side_road"),
    (r"cross ?road|crossroads|four[- ]way", "cross_road"),
    (r"t[- ]?(intersection|junction)|y[- ]?(intersection|junction)", "t_junction"),
    (r"narrow bridge", "narrow_bridge"),
    (r"maximum speed|speed limit", "speed_limit"),
    (r"level crossing|railway crossing|rail crossing", "level_crossing"),
    (
        r"cautionary|warning|ahead|danger|slippery|steep|narrow road|road works|roadworks|men at work|falling rocks|"
        r"cattle|pedestrian crossing|gap in median|hump|rumble|loose gravel|barrier ahead|merging",
        "other_warning",
    ),
    (
        r"mandatory|prohibit|no entry|no parking|no stopping|overtaking|compulsory|give way|stop|one way|u-turn|"
        r"horn|restriction|width limit|height limit|length limit|load limit|axle",
        "other_regulatory",
    ),
    (
        r"information|facility|parking sign|hospital|filling station|toilet|police|airport|bus stop|expressway|"
        r"first aid|eating place|resting place|toll",
        "informatory",
    ),
)


def sign_type(text: str) -> str | None:
    t = text.lower()
    for pattern, kind in TYPE_RULES:
        if re.search(pattern, t):
            return kind
    return None


def _client() -> Any:
    import httpx

    return httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT}, follow_redirects=True)


def _members(client: Any, cat: str, kind: str) -> list[str]:
    out: list[str] = []
    cont: dict[str, str] = {}
    while True:
        d = client.get(API, params={"action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": kind,
                                    "cmlimit": 500, "format": "json", **cont}).json()  # fmt: skip
        out += [m["title"] for m in d.get("query", {}).get("categorymembers", [])]
        if "continue" not in d:
            return out
        cont = d["continue"]


def _clean(html: str) -> str:
    return re.sub(r"<[^>]+>", " ", html or "")


def fetch_templates(dst: Path, size: int = 256) -> list[dict[str, Any]]:
    """Download the free, typed Indian sign drawings as PNG into ``dst``; returns (and writes) their records."""
    client = _client()
    cats = [ROOT, *_members(client, ROOT, "subcat"), *EXTRA_CATEGORIES]
    cats = [c for c in cats if not any(s in c.lower() for s in SKIP_CATEGORIES)]
    titles = sorted({t for c in cats for t in _members(client, c, "file")})
    dst.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for i in range(0, len(titles), 40):
        d = client.get(API, params={"action": "query", "titles": "|".join(titles[i : i + 40]), "prop": "imageinfo",
                                    "iiprop": "extmetadata|url", "iiurlwidth": size, "format": "json"}).json()  # fmt: skip
        for p in d.get("query", {}).get("pages", {}).values():
            info = (p.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata", {})
            licence = meta.get("LicenseShortName", {}).get("value", "")
            if not any(licence.lower().startswith(f) for f in FREE_LICENCES):
                continue
            text = f"{p['title']} {_clean(meta.get('ImageDescription', {}).get('value', ''))} {_clean(meta.get('ObjectName', {}).get('value', ''))}"
            kind = IRC_NUMBERS.get(p["title"].removeprefix("File:")) or sign_type(text)
            if kind is None or not info.get("thumburl"):
                continue
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", p["title"].removeprefix("File:")) + ".png"
            body = client.get(info["thumburl"]).content
            (dst / name).write_bytes(body)
            records.append({"file": name, "title": p["title"], "type": kind, "licence": licence,
                            "page": info.get("descriptionurl"), "description": text[:300]})  # fmt: skip
    (dst / "templates.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    return records


def _rgba(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def _paste(
    rng: random.Random, sign: np.ndarray, bg: np.ndarray
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """``bg`` (BGR) with the RGBA ``sign`` composited onto it after random geometry and lighting; returns the box."""
    import cv2

    h, w = bg.shape[:2]
    side = rng.uniform(0.06, 0.3) * min(h, w)
    s = side / max(sign.shape[:2])
    sg = cv2.resize(
        sign,
        (max(8, round(sign.shape[1] * s)), max(8, round(sign.shape[0] * s))),
        interpolation=cv2.INTER_AREA,
    )
    sh, sw = sg.shape[:2]
    pad = int(0.25 * max(sh, sw))
    canvas = np.zeros((sh + 2 * pad, sw + 2 * pad, 4), np.uint8)
    canvas[pad : pad + sh, pad : pad + sw] = sg
    ch, cw = canvas.shape[:2]
    jitter = 0.12 * max(sh, sw)
    src = np.array(
        [[pad, pad], [pad + sw, pad], [pad + sw, pad + sh], [pad, pad + sh]], dtype=np.float32
    )
    dstp = src + np.array(
        [[rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)] for _ in range(4)],
        dtype=np.float32,
    )
    m = cv2.getPerspectiveTransform(src, dstp)
    rot = cv2.getRotationMatrix2D((cw / 2, ch / 2), rng.uniform(-10, 10), 1.0)
    canvas = cv2.warpPerspective(canvas, m, (cw, ch), flags=cv2.INTER_LINEAR)
    canvas = cv2.warpAffine(canvas, rot, (cw, ch), flags=cv2.INTER_LINEAR)
    x0 = rng.randint(0, max(0, w - cw))
    y0 = rng.randint(0, max(0, int(0.7 * h) - ch)) if h > ch else 0
    region = bg[y0 : y0 + ch, x0 : x0 + cw]
    canvas = canvas[: region.shape[0], : region.shape[1]]
    rgb = canvas[:, :, 2::-1].astype(np.float32)  # RGBA -> BGR
    rgb = rgb * rng.uniform(0.55, 1.25) + rng.uniform(-25, 25)  # light and exposure
    alpha = canvas[:, :, 3:4].astype(np.float32) / 255.0
    region[:] = np.clip(rgb * alpha + region.astype(np.float32) * (1 - alpha), 0, 255).astype(
        np.uint8
    )
    ys, xs = np.nonzero(canvas[:, :, 3] > 127)
    if not len(xs):
        raise ValueError("the sign fell outside the frame")
    return bg, (
        float(x0 + int(np.min(xs))),
        float(y0 + int(np.min(ys))),
        float(x0 + int(np.max(xs)) + 1),
        float(y0 + int(np.max(ys)) + 1),
    )


def render(
    template_dir: Path, backgrounds: Sequence[Path], out: Path, per_type: int = 300,
    tell: Callable[[str], None] = print,
) -> dict[str, int]:  # fmt: skip
    """``per_type`` synthetic crops per sign type with a template, into ``<out>/train/<type>/``."""
    import cv2

    from raasta.models.crops import square_crop

    records = json.loads((template_dir / "templates.json").read_text(encoding="utf-8"))
    by_type: dict[str, list[np.ndarray]] = {}
    for r in records:
        by_type.setdefault(r["type"], []).append(_rgba(template_dir / r["file"]))
    rng = random.Random(SEED)
    bgs = sorted(backgrounds)
    if not bgs:
        raise ValueError("no background frames")
    counts: Counter[str] = Counter()
    for kind, signs in sorted(by_type.items()):
        d = out / "train" / kind
        d.mkdir(parents=True, exist_ok=True)
        while counts[kind] < per_type:
            bg = cv2.imread(str(rng.choice(bgs)), cv2.IMREAD_COLOR)
            if bg is None:
                continue
            try:
                img, box = _paste(rng, rng.choice(signs), bg)
            except ValueError:
                continue
            if rng.random() < 0.4:
                k = rng.choice((3, 5))
                img = cv2.GaussianBlur(img, (k, k), 0)
            noise = np.random.default_rng(rng.randint(0, 2**31)).normal(
                0, rng.uniform(0, 6), img.shape
            )
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            crop = square_crop(img, box)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 95)])
            if not ok:
                continue
            (d / f"syn_{kind}_{counts[kind]:05d}.jpg").write_bytes(
                io.BytesIO(buf.tobytes()).getvalue()
            )
            counts[kind] += 1
        tell(f"{kind}: {counts[kind]} crops from {len(signs)} drawings")
    return dict(counts)
