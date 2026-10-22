"""A page for checking and correcting hand-marked tunnel lamps, opened locally in a browser (nothing is uploaded).

``python -m raasta.tunnel.review`` writes ``review.html`` next to ``images/`` with the current ``labels.json`` built
in. On the page: click adds a lit lamp, shift+click an unlit one, clicking a mark cycles lit → unlit → removed, dragging
with alt held draws an "ignore" rectangle (right-click one to remove it). Arrow keys move between images, C marks
the image as checked. "Save" downloads the corrected ``labels.json``; edits are also kept in the browser meanwhile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Tunnel lamp review</title>
<style>
:root { --bg:#f6f6f4; --fg:#1d1d1b; --muted:#6b6b66; --line:#d8d8d2; --accent:#1f5fbf; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#9a9a94; --line:#33332f; --accent:#7aa7ff; } }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line);
         padding:8px 16px; display:flex; flex-wrap:wrap; gap:8px 16px; align-items:center; }
button, select { font:inherit; padding:4px 10px; border:1px solid var(--line); background:transparent; color:var(--fg);
                 border-radius:6px; cursor:pointer; }
button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
.muted { color:var(--muted); }
#wrap { overflow:auto; padding:8px 16px; }
#stage { position:relative; display:inline-block; }
#stage img { display:block; }
canvas { position:absolute; left:0; top:0; cursor:crosshair; }
label { user-select:none; }
</style></head><body>
<header>
  <button id="prev">&larr;</button><span id="pos"></span><button id="next">&rarr;</button>
  <label><input type="checkbox" id="checked"> checked (C)</label>
  <span id="meta" class="muted"></span>
  <label>zoom <select id="zoom"><option>1</option><option>1.5</option><option>2</option><option>3</option></select></label>
  <span id="counts"></span>
  <span class="muted">click: lit · shift+click: unlit · click a mark: lit→unlit→remove · alt+drag: ignore area · right-click area: remove</span>
  <button id="save" class="primary">Save labels.json</button>
  <label class="muted">load <input type="file" id="load" accept=".json"></label>
</header>
<div id="wrap"><div id="stage"><img id="img"><canvas id="cv"></canvas></div></div>
<script>
const IMAGES = __IMAGES__;
let labels = __LABELS__;
const KEY = "tunnel-lamp-review";
try { const s = localStorage.getItem(KEY); if (s) { const p = JSON.parse(s); if (p && p._saved_from === __STAMP__) labels = p; } } catch (e) {}
labels._saved_from = __STAMP__;
labels._checked = labels._checked || [];
let i = 0, natural = [1, 1], drag = null;
const img = document.getElementById("img"), cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const entry = () => (labels[IMAGES[i].id] = labels[IMAGES[i].id] || { lamps: [], ignore: [] });
const keep = () => { try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {} };
function scale() { return img.clientWidth / natural[0]; }
function show() {
  const im = IMAGES[i];
  img.onload = () => { natural = [img.naturalWidth, img.naturalHeight]; size(); };
  img.src = "images/" + im.id + ".jpg";
  document.getElementById("pos").textContent = (i + 1) + " / " + IMAGES.length;
  document.getElementById("meta").textContent = im.tunnel + " · " + im.camera + " · " + im.id;
  document.getElementById("checked").checked = labels._checked.includes(im.id);
}
function size() {
  const z = parseFloat(document.getElementById("zoom").value);
  const w = Math.min(natural[0], (document.body.clientWidth - 32)) * z;
  img.style.width = w + "px"; cv.width = w; cv.height = w * natural[1] / natural[0]; draw();
}
function draw() {
  const s = scale(), e = entry();
  ctx.clearRect(0, 0, cv.width, cv.height);
  for (const r of e.ignore) { ctx.strokeStyle = "#3c78ff"; ctx.lineWidth = 2; ctx.strokeRect(r[0]*s, r[1]*s, (r[2]-r[0])*s, (r[3]-r[1])*s); }
  e.lamps.forEach(([x, y, st], k) => {
    ctx.strokeStyle = st === "lit" ? "#00e05a" : "#ff3030"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x*s, y*s, 7, 0, 2*Math.PI); ctx.stroke();
  });
  if (drag) { ctx.strokeStyle = "#3c78ff"; ctx.setLineDash([4, 3]); ctx.strokeRect(drag[0], drag[1], drag[2]-drag[0], drag[3]-drag[1]); ctx.setLineDash([]); }
  const lit = e.lamps.filter(l => l[2] === "lit").length;
  document.getElementById("counts").textContent = lit + " lit, " + (e.lamps.length - lit) + " unlit, " + e.ignore.length + " ignore · " + labels._checked.length + " images checked";
}
function at(ev) { const b = cv.getBoundingClientRect(); return [ev.clientX - b.left, ev.clientY - b.top]; }
cv.addEventListener("mousedown", ev => {
  if (ev.button !== 0) return;
  const [px, py] = at(ev);
  if (ev.altKey) { drag = [px, py, px, py]; return; }
  const s = scale(), e = entry();
  const k = e.lamps.findIndex(([x, y]) => Math.hypot(x*s - px, y*s - py) < 9);
  if (k >= 0) { if (e.lamps[k][2] === "lit") e.lamps[k][2] = "unlit"; else e.lamps.splice(k, 1); }
  else e.lamps.push([Math.round(px/s), Math.round(py/s), ev.shiftKey ? "unlit" : "lit"]);
  keep(); draw();
});
cv.addEventListener("mousemove", ev => { if (drag) { const [px, py] = at(ev); drag[2] = px; drag[3] = py; draw(); } });
cv.addEventListener("mouseup", () => {
  if (!drag) return;
  const s = scale(), [a, b, c, d] = drag; drag = null;
  if (Math.abs(c - a) > 4 && Math.abs(d - b) > 4)
    entry().ignore.push([Math.round(Math.min(a, c)/s), Math.round(Math.min(b, d)/s), Math.round(Math.max(a, c)/s), Math.round(Math.max(b, d)/s)]);
  keep(); draw();
});
cv.addEventListener("contextmenu", ev => {
  ev.preventDefault();
  const [px, py] = at(ev), s = scale(), e = entry();
  const k = e.ignore.findIndex(r => px >= r[0]*s && px <= r[2]*s && py >= r[1]*s && py <= r[3]*s);
  if (k >= 0) { e.ignore.splice(k, 1); keep(); draw(); }
});
function go(d) { i = (i + d + IMAGES.length) % IMAGES.length; show(); }
function toggleChecked() {
  const id = IMAGES[i].id, c = labels._checked;
  if (c.includes(id)) c.splice(c.indexOf(id), 1); else c.push(id);
  document.getElementById("checked").checked = c.includes(id); keep(); draw();
}
document.getElementById("prev").onclick = () => go(-1);
document.getElementById("next").onclick = () => go(1);
document.getElementById("checked").onchange = toggleChecked;
document.getElementById("zoom").onchange = size;
window.addEventListener("resize", size);
document.addEventListener("keydown", ev => {
  if (ev.key === "ArrowRight") go(1); else if (ev.key === "ArrowLeft") go(-1);
  else if (ev.key === "c" || ev.key === "C") toggleChecked();
});
document.getElementById("save").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(labels, null, 1)], { type: "application/json" }));
  a.download = "labels.json"; a.click();
};
document.getElementById("load").onchange = ev => {
  const f = ev.target.files[0]; if (!f) return;
  f.text().then(t => { labels = JSON.parse(t); labels._saved_from = __STAMP__; labels._checked = labels._checked || []; keep(); show(); });
};
show();
</script></body></html>
"""


def write_page(folder: Path) -> Path:
    index = [json.loads(line) for line in (folder / "tunnel_images.jsonl").open(encoding="utf-8")]
    images = [
        {"id": r["id"], "tunnel": r["tunnel"], "camera": r["camera"]}
        for r in index
        if (folder / "images" / f"{r['id']}.jpg").exists()
    ]
    labels_path = folder / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
    stamp = int(labels_path.stat().st_mtime) if labels_path.exists() else 0
    page = (PAGE.replace("__IMAGES__", json.dumps(images)).replace("__LABELS__", json.dumps(labels))
            .replace("__STAMP__", str(stamp)))  # fmt: skip
    out = folder / "review.html"
    out.write_text(page, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m raasta.tunnel.review")
    ap.add_argument("--folder", type=Path, default=Path("data/raw/lamps/tunnels"))
    print(write_page(ap.parse_args(argv).folder))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
