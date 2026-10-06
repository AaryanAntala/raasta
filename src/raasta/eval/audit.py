"""Field precision audit of a run's detections (PLAN §11 metric 1, field half).

``sample`` draws a stratified random sample of a run's detections, writes contact sheets (numbered crops with the box
drawn, cut from the privacy-blurred frames) and an audit CSV with an empty ``verdict`` column. A reviewer marks each
crop ``tp`` (right class and place), ``fp`` (wrong) or ``unsure``; ``summarise`` turns the CSV into per-class
precision with a Wilson 95 % interval. ``reviewer`` records who judged: a person, or an AI model, which is not an
independent check and is reported as such.

Precision only: recall needs every object in a frame to be labelled, which this audit does not do.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VERDICTS = ("tp", "fp", "unsure")
COLUMNS = [
    "audit_id",
    "det_id",
    "image_id",
    "class_name",
    "score",
    "sheet",
    "cell",
    "verdict",
    "note",
]
CELL = 256  # crop size on the sheet, pixels
COLS = 4


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for k successes out of n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pick(detections: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Up to ``per_class`` random detections of every class (all of a class when it has fewer)."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in detections.groupby("class_name", sort=True):
        idx = rng.choice(len(g), size=min(per_class, len(g)), replace=False)
        parts.append(g.iloc[np.sort(idx)])
    return pd.concat(parts, ignore_index=True) if parts else detections.iloc[:0]


def sample(run_dir: Path, out_dir: Path, per_class: int = 16, seed: int = 0) -> Path:
    """Write ``audit.csv`` and one contact sheet per class (16 crops each) under ``out_dir``; returns the CSV path."""
    import cv2

    dets = pd.read_parquet(run_dir / "S03_detect" / "detections.parquet")
    images = run_dir / "S02_blur" / "images_blurred"
    chosen = pick(dets, per_class, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for cls, g in chosen.groupby("class_name", sort=True):
        tiles = []
        for cell, d in enumerate(g.itertuples()):
            tiles.append(_crop(cv2, images / f"{d.image_id}.jpg", d, cell))
            rows.append({
                "audit_id": f"{cls}_{cell:02d}", "det_id": d.det_id, "image_id": d.image_id, "class_name": cls,
                "score": round(float(d.score), 3), "sheet": f"{cls}.jpg", "cell": cell, "verdict": "", "note": "",
            })  # fmt: skip
        while len(tiles) % COLS:
            tiles.append(np.full((CELL, CELL, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(tiles[i : i + COLS]) for i in range(0, len(tiles), COLS)])
        cv2.imwrite(str(out_dir / f"{cls}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    csv = out_dir / "audit.csv"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(csv, index=False)
    write_review_page(out_dir, rows)
    return csv


REVIEW_HTML = """<!doctype html><meta charset="utf-8"><title>Raasta audit</title>
<style>body{font:15px system-ui;margin:20px;max-width:1100px}img{max-width:100%;border:1px solid #ccc}
.cells{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin:8px 0 28px}
.c{border:1px solid #ccc;border-radius:6px;padding:6px}.c b{display:block;margin-bottom:4px}
label{margin-right:8px;white-space:nowrap}button{font:inherit;padding:8px 14px}</style>
<h1>Judge each numbered box</h1>
<p>Open the picture, find the numbered square, look at the yellow box and choose: <b>right</b> (the right kind of thing,
in the right place), <b>wrong</b>, or <b>unsure</b>. Then press Download and keep the file as <code>audit.csv</code>;
run <code>raasta eval audit --corridor ... --csv audit.csv --reviewer "your name"</code>.</p>
<div id="app"></div><p><button id="dl">Download audit.csv</button> <span id="n"></span></p>
<script>
const ROWS=__ROWS__;const app=document.getElementById('app');const bySheet={};
ROWS.forEach((r,i)=>{(bySheet[r.sheet]=bySheet[r.sheet]||[]).push(i)});
for(const [sheet,idx] of Object.entries(bySheet)){
 const h=document.createElement('div');h.innerHTML=`<h2>${ROWS[idx[0]].class_name}</h2><img src="${sheet}"><div class="cells"></div>`;app.appendChild(h);
 const box=h.querySelector('.cells');
 idx.forEach(i=>{const r=ROWS[i];const d=document.createElement('div');d.className='c';
  d.innerHTML=`<b>#${r.cell}</b>`+['tp:right','fp:wrong','unsure:unsure'].map(o=>{const [v,t]=o.split(':');return `<label><input type="radio" name="r${i}" value="${v}"> ${t}</label>`}).join('');
  d.addEventListener('change',e=>{r.verdict=e.target.value;count()});box.appendChild(d)})}
function count(){document.getElementById('n').textContent=ROWS.filter(r=>r.verdict).length+' of '+ROWS.length+' judged'}
document.getElementById('dl').onclick=()=>{const cols=Object.keys(ROWS[0]);const q=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const t=[cols.join(',')].concat(ROWS.map(r=>cols.map(c=>q(r[c])).join(','))).join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='audit.csv';a.click()};
count();
</script>"""


def write_review_page(out_dir: Path, rows: list[dict[str, Any]]) -> Path:
    """``review.html`` beside the contact sheets: pick right, wrong or unsure per box and download the filled CSV."""
    page = out_dir / "review.html"
    page.write_text(REVIEW_HTML.replace("__ROWS__", json.dumps(rows)), encoding="utf-8")
    return page


def _crop(cv2: Any, path: Path, d: Any, cell: int) -> np.ndarray:
    """The box with context (twice its size, at least 160 px), box drawn in yellow, cell number top-left."""
    img = cv2.imread(str(path))
    if img is None:
        tile = np.full((CELL, CELL, 3), 200, np.uint8)
    else:
        h, w = img.shape[:2]
        cx, cy = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
        side = max(160.0, 2.0 * max(d.x2 - d.x1, d.y2 - d.y1))
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        img = img.copy()
        cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (0, 215, 255), 2)
        tile = cv2.resize(img[y0:y1, x0:x1], (CELL, CELL), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (34, 24), (0, 0, 0), -1)
    cv2.putText(
        tile, str(cell), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
    )
    cv2.rectangle(tile, (0, 0), (CELL - 1, CELL - 1), (255, 255, 255), 1)
    return tile


def summarise(csv: Path, *, corridor: str, run_id: str, reviewer: str) -> dict[str, Any]:
    """Per-class precision (tp / (tp + fp); ``unsure`` left out and counted) with Wilson 95 % intervals."""
    a = pd.read_csv(csv, dtype={"verdict": str}).fillna({"verdict": ""})
    bad = sorted(set(a["verdict"]) - set(VERDICTS) - {""})
    if bad:
        raise ValueError(f"unknown verdicts {bad}; use {VERDICTS}")
    if (a["verdict"] == "").any():
        raise ValueError(f"{int((a['verdict'] == '').sum())} crops have no verdict yet")
    per_class: dict[str, Any] = {}
    for cls, g in a.groupby("class_name", sort=True):
        tp, fp = int((g["verdict"] == "tp").sum()), int((g["verdict"] == "fp").sum())
        lo, hi = wilson(tp, tp + fp)
        per_class[str(cls)] = {
            "n": len(g), "tp": tp, "fp": fp, "unsure": int((g["verdict"] == "unsure").sum()),
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "ci95": [round(lo, 3), round(hi, 3)] if tp + fp else None,
        }  # fmt: skip
    tp = sum(v["tp"] for v in per_class.values())
    fp = sum(v["fp"] for v in per_class.values())
    lo, hi = wilson(tp, tp + fp)
    return {
        "corridor": corridor, "run_id": run_id, "reviewer": reviewer, "kind": "field precision audit",
        "note": "Random sample per class; precision only (recall needs fully labelled frames). Classes are "
        "equally sampled, so the pooled figure is a macro view, not the share of all detections that are right.",
        "per_class": per_class,
        "pooled": {"tp": tp, "fp": fp, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                   "ci95": [round(lo, 3), round(hi, 3)]},
    }  # fmt: skip


def write_summary(summary: dict[str, Any], metrics_dir: Path) -> Path:
    """``metrics/field_audit.json`` keyed by corridor (other corridors' entries kept)."""
    path = metrics_dir / "field_audit.json"
    doc = json.loads(path.read_text()) if path.exists() else {}
    old = doc.get(summary["corridor"])
    if old:  # classes audited earlier stay; the ones in this audit are replaced
        merged = {**old["per_class"], **summary["per_class"]}
        summary = {**summary, "per_class": merged}
        tp = sum(v["tp"] for v in merged.values())
        fp = sum(v["fp"] for v in merged.values())
        lo, hi = wilson(tp, tp + fp)
        summary["pooled"] = {"tp": tp, "fp": fp, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                             "ci95": [round(lo, 3), round(hi, 3)]}  # fmt: skip
    doc[summary["corridor"]] = summary
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path


# ---- frame-level recall ----------------------------------------------------------------------------------------
FRAME_VERDICTS = ("ok", "partial", "missed", "clean", "fp_only", "unsure")
PAVEMENT = ("pothole", "alligator_crack", "longitudinal_crack", "transverse_crack")


def frame_sample(
    run_dir: Path, out_dir: Path, n: int = 16, seed: int = 0, per_sheet: int = 2
) -> Path:
    """Random kept frames with the pavement boxes drawn, road area only, ``per_sheet`` frames to a sheet.

    The reviewer says, per frame: ``ok`` (all visible distress is boxed), ``partial`` (some is not), ``missed``
    (distress is visible and nothing is boxed), ``clean`` (no distress, no boxes), ``fp_only`` (boxes, no distress)
    or ``unsure``. Only a coarse frame-level recall results; it does not count individual cracks."""
    import cv2

    qc = pd.read_parquet(run_dir / "S01_ingest" / "images_qc.parquet")
    dets = pd.read_parquet(run_dir / "S03_detect" / "detections.parquet")
    dets = dets[dets["class_name"].isin(PAVEMENT)]
    images = run_dir / "S02_blur" / "images_blurred"
    ids = qc.loc[qc["keep"], "image_id"].to_numpy()
    rng = np.random.default_rng(seed)
    pick_ids = list(rng.choice(ids, size=min(n, len(ids)), replace=False))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for k, iid in enumerate(pick_ids):
        img = cv2.imread(str(images / f"{iid}.jpg"))
        h, w = img.shape[:2]
        for d in dets[dets["image_id"] == iid].itertuples():
            cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (0, 215, 255), 3)
        top = int(h * 0.45)
        crop = cv2.resize(
            img[top:], (1000, int(1000 * (h - top) / w)), interpolation=cv2.INTER_AREA
        )
        cv2.rectangle(crop, (0, 0), (60, 28), (0, 0, 0), -1)
        cv2.putText(
            crop, str(k), (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
        )
        tiles.append(crop)
        rows.append({"frame_no": k, "image_id": iid, "sheet": f"frames_{k // per_sheet:02d}.jpg",
                     "n_boxes": int((dets["image_id"] == iid).sum()), "verdict": "", "note": ""})  # fmt: skip
        if len(tiles) == per_sheet or k == len(pick_ids) - 1:
            cv2.imwrite(
                str(out_dir / f"frames_{k // per_sheet:02d}.jpg"),
                np.vstack(tiles),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            tiles = []
    csv = out_dir / "frames.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv


def frame_summary(csv: Path, *, corridor: str, run_id: str, reviewer: str) -> dict[str, Any]:
    """Frame-level recall from a filled ``frames.csv``: ``ok + partial`` over frames with visible distress is the
    share where at least some distress is found; ``ok`` alone is the share where all of it is."""
    a = pd.read_csv(csv, dtype={"verdict": str}).fillna({"verdict": ""})
    bad = sorted(set(a["verdict"]) - set(FRAME_VERDICTS))
    if bad or (a["verdict"] == "").any():
        raise ValueError(
            f"every frame needs a verdict from {FRAME_VERDICTS}; found {bad or 'blanks'}"
        )
    c = a["verdict"].value_counts().to_dict()
    ok, part, miss = c.get("ok", 0), c.get("partial", 0), c.get("missed", 0)
    vis = ok + part + miss
    some = wilson(ok + part, vis)
    allv = wilson(ok, vis)
    return {
        "corridor": corridor, "run_id": run_id, "reviewer": reviewer, "kind": "frame-level recall audit",
        "frames": len(a), "counts": {k: int(v) for k, v in c.items()}, "frames_with_visible_distress": int(vis),
        "found_some": {"share": round((ok + part) / vis, 3) if vis else None, "ci95": [round(x, 3) for x in some]},
        "found_all": {"share": round(ok / vis, 3) if vis else None, "ci95": [round(x, 3) for x in allv]},
        "note": "Coarse: per frame, not per crack. Random frames, judged by eye (AI-assisted, not independent).",
    }  # fmt: skip


def write_frame_summary(summary: dict[str, Any], metrics_dir: Path) -> Path:
    path = metrics_dir / "field_recall.json"
    doc = json.loads(path.read_text()) if path.exists() else {}
    doc[summary["corridor"]] = summary
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path
