"""Kaggle script: train Model B v1 (traffic signs and faded lane markings) and save weights, metrics, manifests.

Data: MTSD (CC BY-NC-SA, tier poc; every sign category is the single class traffic_sign; a capped, hash-chosen subset
of the official splits, downscaled to 1280 px) plus the faded-line boxes (D44) of RDD2022 India. There is no public
data for crash_barrier or delineator, so the model cannot detect them yet; they come from the field labels.
Starts from generic COCO weights. Ends when training ends; hard time cap.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)


def find(pattern: str, up: int = 0) -> Path:
    """First match under /kaggle/input (the mount path differs between Kaggle versions)."""
    hit = next(Path("/kaggle/input").rglob(pattern), None)
    if hit is None:
        raise FileNotFoundError(
            f"nothing matching {pattern} under /kaggle/input; is the dataset attached?"
        )
    return hit.parents[up - 1] if up else hit


CODE = find("raasta/__init__.py", 3)
sys.path.insert(0, str(CODE / "src") if (CODE / "src").exists() else str(CODE))

from ultralytics.data.utils import check_det_dataset  # noqa: E402

from raasta.core.config import load_config  # noqa: E402
from raasta.training.convert.mtsd import convert_model_b  # noqa: E402
from raasta.training.train_detector import TrainSettings, train_detector  # noqa: E402

OUT = Path("/kaggle/working")
cfg = load_config(CODE / "configs")
try:
    m = convert_model_b(
        OUT / "data" / "model_b",
        cfg,
        mtsd_root=find("_annotations.coco.json", 2),
        rdd_root=find("xmls", 4),
        mtsd_max_images={"train": 6000, "val": 600, "test": 600},
        seed=0,
        resize_max_side=1280,
    )
    print("dataset", m.n_images, m.boxes_per_class, flush=True)
    data = OUT / "data" / "model_b" / "data.yaml"
    check_det_dataset(str(data))  # fail in seconds, not after the first epoch, if a path is wrong
    result = train_detector(
        TrainSettings(
            data=data,
            init_weights="yolov8s.pt",
            out_dir=OUT / "out",
            run_name="model_b_v1",
            imgsz=960,
            epochs=30,
            batch=16,
            time_hours=0.75,
        )
    )
    print("model_b_v1", json.dumps(result["test"]["overall"]), flush=True)
    shutil.copy2(
        OUT / "data" / "model_b" / "manifest.json", OUT / "out" / "dataset_manifest_model_b.json"
    )
    print("done", flush=True)
finally:  # keep the outputs small (weights, metrics, manifests), also after a failure
    shutil.rmtree(OUT / "data", ignore_errors=True)
    shutil.rmtree(OUT / "out" / "runs", ignore_errors=True)
