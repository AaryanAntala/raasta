"""Kaggle script: sign detector v2 (class traffic_sign only), trained to ignore advertisement and shop boards.

Why: the 8 October 2026 human audit judged only 14 of 31 sign boxes right (billboards, shop boards, vehicle rears). Data:
MTSD signs (CC BY-NC-SA, tier poc; capped hash-chosen subset, as for Model B v1) plus Indian highway frames of the
mapdistill set whose sign boxes come from Mapillary's own detections (``mapillary_signs.py``; CC BY-SA, tier poc).
Advertisement, store and banner boards are unlabelled in those frames, so they are background. The Indian training
frames are repeated three times so they weigh against the larger MTSD part. Evaluated on MTSD test, on the Indian
validation areas (whole areas held out) and on both together. Exports ONNX for CPU inference. Hard time cap.
"""

import json
import shutil
import subprocess
import sys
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

from raasta.core.config import load_config  # noqa: E402
from raasta.training.convert.mtsd import convert_model_b  # noqa: E402
from raasta.training.train_detector import (  # noqa: E402
    TrainSettings,
    per_class_metrics,
    train_detector,
)

OUT = Path("/kaggle/working")
ROOT = OUT / "data" / "sign"
REPEAT = 3
cfg = load_config(CODE / "configs")
try:
    m = convert_model_b(
        ROOT, cfg, mtsd_root=find("_annotations.coco.json", 2), rdd_root=None,
        mtsd_max_images={"train": 6000, "val": 600, "test": 600}, seed=0, resize_max_side=1280,
    )  # fmt: skip
    print("mtsd", m.n_images, m.boxes_per_class, flush=True)

    # the Indian frames: images from the mapdistill dataset, sign labels from the mapsigns dataset
    img_root = find("1000237955379778.jpg", 2)  # .../images (mapdistill)
    lab_root = (
        find("stats_signs.json", 1) / "labels"
    )  # the mapsigns dataset (label files share names with mapdistill's)
    indian = {"train": 0, "val": 0}
    for split in ("train", "val"):
        (ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in sorted((img_root / split).glob("*.jpg")):
            lab = lab_root / split / f"{img.stem}.txt"
            if not lab.exists():  # its detections request failed: no label, so leave it out
                continue
            for k in range(REPEAT if split == "train" else 1):
                name = f"in_{img.stem}_r{k}"
                shutil.copy2(img, ROOT / "images" / split / f"{name}.jpg")
                shutil.copy2(lab, ROOT / "labels" / split / f"{name}.txt")
            indian[split] += 1
    print("indian images", indian, flush=True)
    (ROOT / "data.yaml").write_text(
        f"path: {ROOT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: traffic_sign\n"
    )
    (ROOT / "indian_val.txt").write_text(
        "\n".join(str(p) for p in sorted((ROOT / "images" / "val").glob("in_*.jpg"))) + "\n"
    )
    (ROOT / "indian_val.yaml").write_text(
        f"path: {ROOT}\ntrain: indian_val.txt\nval: indian_val.txt\nnames:\n  0: traffic_sign\n"
    )
    check_det_dataset(str(ROOT / "data.yaml"))
    result = train_detector(
        TrainSettings(
            data=ROOT / "data.yaml", init_weights="yolov8s.pt", out_dir=OUT / "out", run_name="sign_v2",
            imgsz=960, epochs=40, batch=16, patience=10, time_hours=2.0, workers=4,
        )
    )  # fmt: skip
    print("sign_v2 test (MTSD)", json.dumps(result["test"]["overall"]), flush=True)
    best = YOLO(str(OUT / "out" / "sign_v2.pt"))
    res = best.val(
        data=str(ROOT / "indian_val.yaml"),
        split="val",
        imgsz=960,
        batch=16,
        conf=0.001,
        iou=0.6,
        plots=False,
    )
    india = per_class_metrics(res)
    (OUT / "out" / "sign_v2_indian_val.json").write_text(json.dumps(india, indent=2))
    print("sign_v2 Indian val", json.dumps(india["overall"]), flush=True)
    onnx = best.export(format="onnx", imgsz=960, dynamic=True, simplify=True)
    if Path(onnx).resolve() != (OUT / "out" / "sign_v2.onnx").resolve():
        shutil.copy2(onnx, OUT / "out" / "sign_v2.onnx")
    shutil.copy2(ROOT / "manifest.json", OUT / "out" / "dataset_manifest_sign_v2.json")
    (OUT / "out" / "indian_counts.json").write_text(json.dumps(indian))
    print("done", flush=True)
finally:
    shutil.rmtree(OUT / "data", ignore_errors=True)
    shutil.rmtree(OUT / "out" / "runs", ignore_errors=True)
