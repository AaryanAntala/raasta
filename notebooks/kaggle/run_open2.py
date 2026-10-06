"""Kaggle script: two more supplementary detectors (ADR-021). Set WHICH to "patch", "barrier" or "wear".

- patch: SVRDD (Zenodo 10100129, CC BY 4.0), Baidu street-view images of Beijing roads with patch boxes (class ids 5
  and 6 are longitudinal and transverse patches (0 and 1 are cracks; 4 is manhole covers)). Trained on the patch class only; every other damage label is dropped,
  so cracks and potholes next to a patch are hard negatives. Held-out districts: Fengtai (val), Dongcheng (test).
- barrier: crash barriers (guard rail, concrete block, median barrier) and drain inlets (catch basins) from Mapillary's
  own segmentation of Indian highway images (`raasta data mapillary-distill`), attached as the private dataset
  `raasta-mapdistill`. Held-out areas are chosen at build time. Distilled labels: the model inherits Mapillary's errors.
- wear: Attain (Mendeley, CC BY 4.0): raveling and weathering as ravelling, lane/shoulder drop-off as edge_break.
Hard time cap; ends when done.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

WHICH = "patch"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)


def find(pattern: str, up: int = 0) -> Path:
    hit = next(Path("/kaggle/input").rglob(pattern), None)
    if hit is None:
        raise FileNotFoundError(f"nothing matching {pattern} under /kaggle/input")
    return hit.parents[up - 1] if up else hit


CODE = find("raasta/__init__.py", 3)
sys.path.insert(0, str(CODE / "src") if (CODE / "src").exists() else str(CODE))

from ultralytics import YOLO  # noqa: E402

from raasta.training.convert.common import Box, ImageRecord, write_yolo_dataset  # noqa: E402
from raasta.training.train_detector import TrainSettings, train_detector  # noqa: E402

OUT = Path("/kaggle/working")
TMP = Path("/tmp/open2")
TMP.mkdir(parents=True, exist_ok=True)


def svrdd() -> Path:
    import cv2

    z = TMP / "svrdd.zip"
    subprocess.run(
        ["wget", "-q", "-O", str(z), "https://zenodo.org/api/records/10100129/files/SVRDD_YOLO.zip/content"], check=True
    )
    subprocess.run(["unzip", "-q", "-o", str(z), "-d", str(TMP / "raw")], check=True)
    z.unlink()
    root = next((TMP / "raw").glob("SVRDD_YOLO"))
    recs = []
    for district in sorted(p for p in root.iterdir() if p.is_dir()):
        split = {"Fengtai": "val", "Dongcheng": "test"}.get(district.name, "train")
        for img in sorted((district / "images").glob("*.jpg")):
            lab = district / "labels" / f"{img.stem}.txt"
            im = cv2.imread(str(img))
            if im is None:
                continue
            h, w = im.shape[:2]
            boxes = []
            for ln in (lab.read_text().splitlines() if lab.exists() else []):
                p = ln.split()
                if len(p) == 5 and int(p[0]) in (5, 6):  # longitudinal and transverse patch (ids checked by eye, ADR-022)  # longitudinal and transverse patch
                    cx, cy, bw, bh = (float(v) for v in p[1:])
                    boxes.append(Box("patch", (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
            recs.append(ImageRecord(f"{district.name}_{img.stem}", img, w, h, district.name, district.name, boxes, split))
    print("svrdd images", len(recs), "with patch", sum(1 for r in recs if r.boxes), flush=True)
    write_yolo_dataset(
        recs, ["patch"], TMP / "ds_patch", name="svrdd_patch", version="1", source="SVRDD, Zenodo 10100129",
        licence="CC-BY-4.0", licence_tier="production", role="A", seed=0, link=False,
    )
    return TMP / "ds_patch" / "data.yaml"


def wear() -> Path:
    import httpx

    from raasta.core.config import load_config
    from raasta.training.convert.open_sets import convert_wear, download_attain

    client = httpx.Client(timeout=180, follow_redirects=True)
    print("attain files", download_attain(TMP / "attain", lambda u: client.get(u).content), flush=True)
    m = convert_wear(TMP / "attain", TMP / "ds_wear", load_config(CODE / "configs"))
    print("wear dataset", m.n_images, m.boxes_per_class, flush=True)
    return TMP / "ds_wear" / "data.yaml"


def barrier() -> Path:
    root = next(p.parent for p in Path("/kaggle/input").rglob("data.yaml") if "mapdistill" in str(p))
    (TMP / "ds_barrier").mkdir(exist_ok=True)
    shutil.copytree(root, TMP / "ds_barrier", dirs_exist_ok=True)
    y = TMP / "ds_barrier" / "data.yaml"
    y.write_text(
        f"path: {TMP / 'ds_barrier'}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: crash_barrier\n  1: drain\n"
    )
    return y


if WHICH == "patch":
    data, imgsz, epochs, batch = svrdd(), 1024, 60, 16
elif WHICH == "wear":
    data, imgsz, epochs, batch = wear(), 640, 120, 32
else:
    data, imgsz, epochs, batch = barrier(), 960, 60, 16
r = train_detector(
    TrainSettings(
        data=data, init_weights="yolov8s.pt", out_dir=OUT / "out", run_name=f"supp_{WHICH}_v1", imgsz=imgsz,
        epochs=epochs, batch=batch, patience=15, time_hours=1.3, workers=4,
    )
)
print(WHICH, "val", json.dumps(r["val"]["per_class"]), "test", json.dumps(r["test"]["per_class"]), flush=True)
onnx = YOLO(str(OUT / "out" / f"supp_{WHICH}_v1.pt")).export(format="onnx", imgsz=imgsz, dynamic=True, simplify=True)
if Path(onnx).resolve() != (OUT / "out" / f"supp_{WHICH}_v1.onnx").resolve():
    shutil.copy2(onnx, OUT / "out" / f"supp_{WHICH}_v1.onnx")
shutil.rmtree(TMP, ignore_errors=True)
