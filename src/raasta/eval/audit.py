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
            "reviewer": reviewer,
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


def write_summary(
    summary: dict[str, Any], metrics_dir: Path, filename: str = "field_audit.json"
) -> Path:
    """``metrics/<filename>`` keyed by corridor (other corridors' entries kept). Human audits go to their own file."""
    path = metrics_dir / filename
    doc = json.loads(path.read_text()) if path.exists() else {}
    old = doc.get(summary["corridor"])
    if old:  # classes audited earlier stay; the ones in this audit are replaced
        kept = {
            k: {"reviewer": old["reviewer"], **v} for k, v in old["per_class"].items()
        }  # older entries: their reviewer
        merged = {**kept, **summary["per_class"]}
        who = {v["reviewer"] for v in merged.values()}
        summary = {
            **summary,
            "per_class": merged,
            "reviewer": summary["reviewer"] if len(who) == 1 else "per class (see each class)",
        }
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


# ---- findings audit -----------------------------------------------------------------------------------------
FINDING_VERDICTS = ("there", "absent", "not_required", "unsure")
FINDING_COLUMNS = [
    "finding_id", "raasta_says", "criticality", "rule_id", "expected", "chainage_m", "lat", "lon", "citation",
    "images", "verdict", "note",
]  # fmt: skip


def _expected(req: dict[str, Any], asset: str | None) -> str:
    what = (req.get("sign_type") or "").replace("_", " ")
    kind = (
        f"a {what} sign"
        if asset == "traffic_sign" and what
        else (asset or "an asset").replace("_", " ")
    )
    side = {"L": "on the left", "R": "on the right"}.get(req.get("side") or "", "on either side")
    return f"{kind} {side}, between {req['window_start_m'] / 1000:.2f} and {req['window_end_m'] / 1000:.2f} km"


def findings_sample(
    repo: Any, run_dir: Path, out_dir: Path, max_items: int = 40, ok_items: int = 8, seed: int = 0
) -> Path:
    """Findings to be judged by a person: every critical and major gap, a random share of the advisory ones, and a few
    "present" results (to catch an asset Raasta wrongly thinks is there). Writes the evidence photos with the
    detections drawn, ``findings.csv`` and ``findings_review.html``."""
    import cv2

    rng = np.random.default_rng(seed)
    allf = repo.findings(None, None)
    gaps = [f for f in allf if f["finding_type"] in ("missing", "faded", "damaged", "obscured")]
    strong = [f for f in gaps if f["criticality"] in ("critical", "major")]
    rest = [f for f in gaps if f["criticality"] not in ("critical", "major")]
    take = max(0, max_items - len(strong))
    pick = (
        strong
        + [rest[i] for i in sorted(rng.choice(len(rest), size=min(take, len(rest)), replace=False))]
        if rest
        else strong
    )
    oks = [f for f in allf if f["finding_type"] == "present_ok"]
    pick += (
        [oks[i] for i in sorted(rng.choice(len(oks), size=min(ok_items, len(oks)), replace=False))]
        if oks
        else []
    )
    det = pd.read_parquet(run_dir / "S03_detect" / "detections.parquet")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for f in pick:
        full = repo.finding(f["finding_id"])
        req = full.get("requirement") or {}
        files = []
        for k, iid in enumerate(f["evidence_image_ids"][:3]):
            img = cv2.imread(str(run_dir / "S02_blur" / "images_blurred" / f"{iid}.jpg"))
            if img is None:
                continue
            for d in det[det["image_id"] == iid].itertuples():
                hot = f["asset_type"] and str(d.class_name) == f["asset_type"]
                cv2.rectangle(
                    img,
                    (int(d.x1), int(d.y1)),
                    (int(d.x2), int(d.y2)),
                    (0, 215, 255) if hot else (200, 200, 200),
                    4 if hot else 2,
                )
            h, w = img.shape[:2]
            name = f"{f['finding_id']}_{k}.jpg"
            cv2.imwrite(
                str(out_dir / name),
                cv2.resize(img, (1000, int(1000 * h / w))),
                [cv2.IMWRITE_JPEG_QUALITY, 88],
            )
            files.append(name)
        rows.append({
            "finding_id": f["finding_id"], "raasta_says": f["finding_type"], "criticality": f["criticality"] or "",
            "rule_id": f["rule_id"] or "", "expected": _expected(req, f["asset_type"]) if req else "",
            "chainage_m": round(float(f["chainage_m"]), 1), "lat": round(float(f["lat"]), 6), "lon": round(float(f["lon"]), 6),
            "citation": f.get("citation") or "", "images": "|".join(files), "verdict": "", "note": "",
        })  # fmt: skip
    csv = out_dir / "findings.csv"
    pd.DataFrame(rows, columns=FINDING_COLUMNS).to_csv(csv, index=False)
    (out_dir / "findings_review.html").write_text(
        FINDINGS_HTML.replace("__ROWS__", json.dumps(rows)), encoding="utf-8"
    )
    return csv


FINDINGS_HTML = """<!doctype html><meta charset="utf-8"><title>Raasta findings audit</title>
<style>body{font:15px system-ui;margin:20px auto;max-width:1060px;padding:0 12px}.card{border:1px solid #ccc;border-radius:10px;padding:14px;margin:18px 0}
.card img{max-width:100%;border:1px solid #ddd;margin:6px 0}.say{font-weight:600}.tag{background:#eee;border-radius:6px;padding:2px 8px;margin-right:6px}
label{display:block;margin:5px 0}textarea{width:100%;font:inherit}button{font:inherit;padding:8px 14px}small{color:#555}</style>
<h1>Judge each finding</h1>
<p>Each card says what Raasta concluded and what the rule expects. Look at the photos (yellow boxes are what the detector
found; grey boxes are other detections) and answer from what you can see. If the photos are not enough, use the map link.
Then press Download and send back <code>findings.csv</code>.</p>
<div id="app"></div><p><button id="dl">Download findings.csv</button> <span id="n"></span></p>
<script>
const ROWS=__ROWS__;const app=document.getElementById('app');
const SAY={missing:'MISSING: Raasta says the expected asset is not there',present_ok:'PRESENT: Raasta says the expected asset is there',faded:'FADED',damaged:'DAMAGED',obscured:'OBSCURED'};
ROWS.forEach((r,i)=>{const d=document.createElement('div');d.className='card';
 const miss=r.raasta_says!=='present_ok';
 d.innerHTML=`<div><span class="tag">${r.finding_id}</span><span class="tag">${r.criticality||'no criticality'}</span><span class="tag">${r.rule_id}</span><span class="tag">km ${(r.chainage_m/1000).toFixed(2)}</span></div>
 <p class="say">${SAY[r.raasta_says]||r.raasta_says}</p><p>Expected: <b>${r.expected}</b><br><small>${r.citation}</small></p>
 ${r.images.split('|').filter(Boolean).map(f=>`<a href="${f}" target="_blank"><img src="${f}" loading="lazy"></a>`).join('')}
 <p><a href="https://www.google.com/maps?q=${r.lat},${r.lon}" target="_blank" rel="noopener">Open the place on a map</a></p>
 ${[['there','The asset IS there'],['absent','The asset is NOT there'],['not_required','Not needed here (the rule should not apply)'],['unsure','Cannot tell from the photos']].map(([v,t])=>`<label><input type="radio" name="r${i}" value="${v}"> ${t}</label>`).join('')}
 <textarea rows="1" placeholder="Note (optional)"></textarea>`;
 d.addEventListener('change',e=>{if(e.target.type==='radio'){r.verdict=e.target.value;count()}});
 d.querySelector('textarea').addEventListener('input',e=>{r.note=e.target.value});app.appendChild(d)});
function count(){document.getElementById('n').textContent=ROWS.filter(r=>r.verdict).length+' of '+ROWS.length+' judged'}
document.getElementById('dl').onclick=()=>{const cols=Object.keys(ROWS[0]);const q=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const t=[cols.join(',')].concat(ROWS.map(r=>cols.map(c=>q(r[c])).join(','))).join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='findings.csv';a.click()};
count();
</script>"""


def findings_summary(csv: Path, *, corridor: str, run_id: str, reviewer: str) -> dict[str, Any]:
    """How often Raasta's findings were right, from a filled ``findings.csv``. A "missing" finding is right when the
    asset is absent, a detector miss when it is there, and a rule problem when it was not needed; a "present" result is
    right when the asset is there. ``unsure`` answers are counted and left out."""
    a = pd.read_csv(csv, dtype={"verdict": str, "note": str}).fillna({"verdict": "", "note": ""})
    bad = sorted(set(a["verdict"]) - set(FINDING_VERDICTS))
    if bad or (a["verdict"] == "").any():
        raise ValueError(
            f"every finding needs a verdict from {FINDING_VERDICTS}; found {bad or 'blanks'}"
        )

    def block(sub: pd.DataFrame, right: str) -> dict[str, Any]:
        c = sub["verdict"].value_counts().to_dict()
        n = sum(v for k, v in c.items() if k != "unsure")
        lo, hi = wilson(int(c.get(right, 0)), n)
        return {
            "judged": len(sub), "unsure": int(c.get("unsure", 0)), "right": int(c.get(right, 0)),
            "counts": {k: int(v) for k, v in c.items()},
            "share_right": round(c.get(right, 0) / n, 3) if n else None,
            "ci95": [round(lo, 3), round(hi, 3)] if n else None,
        }  # fmt: skip

    gaps = a[a["raasta_says"] != "present_ok"]
    oks = a[a["raasta_says"] == "present_ok"]
    out: dict[str, Any] = {
        "corridor": corridor, "run_id": run_id, "reviewer": reviewer, "kind": "findings audit",
        "gap_findings": block(gaps, "absent"),
        "by_criticality": {str(k): block(g, "absent") for k, g in gaps.groupby("criticality")},
        "by_rule": {str(k): block(g, "absent") for k, g in gaps.groupby("rule_id")},
        "present_results": block(oks, "there") if len(oks) else None,
        "note": "Judged by a person from the photos. Samples are small: read the ranges, not just the shares.",
    }  # fmt: skip
    return out


def write_findings_summary(summary: dict[str, Any], metrics_dir: Path) -> Path:
    path = metrics_dir / "field_findings.json"
    doc = json.loads(path.read_text()) if path.exists() else {}
    doc[summary["corridor"]] = summary
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path
