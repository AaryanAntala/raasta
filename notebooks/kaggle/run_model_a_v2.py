"""Kaggle script: Model A v2, trained on all street-level countries of RDD2022 (ADR-017).

Data: the official RDD2022 release on figshare (article 21431547, CC BY 4.0), downloaded here. China_Drone is
left out (top-down drone views, not a vehicle camera). Images are downscaled to 1280 px on their longer side.
India keeps exactly the split it had for Model A v1 (splits hash the image name with the same seed), so the India
test numbers of v1 and v2 compare like for like: the script evaluates v2 on that India test split separately.
Class codes the taxonomy does not know (if any) are dropped and listed in the output. Starts from COCO weights.
Exports ONNX for CPU inference. Hard time cap; ends when done.
"""

import json
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)


def find(pattern: str, up: int = 0) -> Path:
    hit = next(Path("/kaggle/input").rglob(pattern), None)
    if hit is None:
        raise FileNotFoundError(
            f"nothing matching {pattern} under /kaggle/input; is the dataset attached?"
        )
    return hit.parents[up - 1] if up else hit


CODE = find("raasta/__init__.py", 3)
sys.path.insert(0, str(CODE / "src") if (CODE / "src").exists() else str(CODE))

from ultralytics import YOLO  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402

from raasta.core.config import DatasetClassMap, load_config  # noqa: E402
from raasta.training.convert.rdd2022 import convert, parse_voc  # noqa: E402
from raasta.training.train_detector import (  # noqa: E402
    TrainSettings,
    per_class_metrics,
    train_detector,
)

URL = "https://ndownloader.figshare.com/files/38030910"
COUNTRIES = ["China_MotorBike", "Czech", "India", "Japan", "Norway", "United_States"]
TMP = Path("/tmp/rdd")  # the zip and its contents do not fit in /kaggle/working
OUT = Path("/kaggle/working")
cfg = load_config(CODE / "configs")
try:
    TMP.mkdir(parents=True, exist_ok=True)
    zpath = TMP / "rdd2022.zip"
    subprocess.run(["wget", "-q", "-O", str(zpath), URL], check=True)
    with zipfile.ZipFile(zpath) as z:  # the release holds one zip per country
        inner = [n for n in z.namelist() if n.endswith(".zip") and Path(n).stem in COUNTRIES]
        for n in inner:
            z.extract(n, TMP)
    zpath.unlink()
    for n in inner:
        cz = TMP / n
        with zipfile.ZipFile(cz) as z:
            z.extractall(TMP / "countries")
        cz.unlink()
    src = next(p for p in (TMP / "countries").rglob("India") if p.is_dir() and (p / "train").exists()).parent
    print("countries at", src, sorted(p.name for p in src.iterdir()), flush=True)
    codes: Counter[str] = Counter()
    for c in COUNTRIES:
        for xml in (src / c / "train" / "annotations" / "xmls").glob("*.xml"):
            codes.update(code for code, *_ in parse_voc(xml)[2])
    unknown = sorted(set(codes) - set(cfg.taxonomy.rdd2022))
    for code in unknown:  # recorded in the output; never mapped to a class silently
        cfg.taxonomy.rdd2022[code] = DatasetClassMap(model="drop")
    print("codes", dict(codes), "dropped as unknown", unknown, flush=True)
    data_root = TMP / "data"  # converted images (about 10 GB) also stay out of /kaggle/working
    m = convert(
        src, data_root / "all", cfg, seed=0, only=COUNTRIES, link=False, resize_max_side=1280
    )
    india = convert(src, data_root / "india", cfg, seed=0, only=["India"], link=True)
    print("dataset", m["A"].n_images, m["A"].boxes_per_class, flush=True)
    data = data_root / "all" / "model_a" / "data.yaml"
    check_det_dataset(str(data))
    result = train_detector(
        TrainSettings(
            data=data, init_weights="yolov8s.pt", out_dir=OUT / "out", run_name="model_a_v2",
            imgsz=640, epochs=60, batch=32, patience=12, time_hours=7.5, workers=4,
        )
    )  # fmt: skip
    print("model_a_v2 all-country test", json.dumps(result["test"]["overall"]), flush=True)
    best = YOLO(str(OUT / "out" / "model_a_v2.pt"))
    india_yaml = data_root / "india" / "model_a" / "data.yaml"
    res = best.val(
        data=str(india_yaml), split="test", imgsz=640, batch=32, conf=0.001, iou=0.6, plots=False
    )
    india_test = per_class_metrics(res)
    (OUT / "out" / "model_a_v2_india_test.json").write_text(json.dumps(india_test, indent=2))
    print("model_a_v2 India test", json.dumps(india_test["overall"]), flush=True)
    onnx = best.export(format="onnx", imgsz=640, dynamic=True, simplify=True)
    if Path(onnx).resolve() != (OUT / "out" / "model_a_v2.onnx").resolve():  # the export may already write it there
        shutil.copy2(onnx, OUT / "out" / "model_a_v2.onnx")
    shutil.copy2(
        data_root / "all" / "model_a" / "manifest.json",
        OUT / "out" / "dataset_manifest_model_a_v2.json",
    )
    (OUT / "out" / "rdd2022_codes.json").write_text(
        json.dumps({"codes": dict(codes), "dropped_unknown": unknown})
    )
    print("done", flush=True)
finally:
    shutil.rmtree(OUT / "out" / "runs", ignore_errors=True)
    shutil.rmtree(TMP, ignore_errors=True)
