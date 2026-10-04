"""Kaggle script: train Model A (pavement distress) twice and save weights, metrics and manifests.

Run 1 starts from the generic COCO yolov8s weights: its numbers on the public India split are clean.
Run 2 starts from the public RDD2022-pretrained weights (dronefreak/rdd2022-yolov8s on Hugging Face, AGPL-3.0,
tier poc). Those weights saw a random 70 % of RDD2022 including India, so their numbers on our India split are
optimistic; the honest test is the field held-out stretch. Both runs have a hard time cap. The script ends when
training ends, so nothing keeps running or billing afterwards.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics", "huggingface_hub"], check=True
)


def find(pattern: str, up: int = 0) -> Path:
    """First match under /kaggle/input (the mount path differs between Kaggle versions)."""
    hit = next(Path("/kaggle/input").rglob(pattern), None)
    if hit is None:
        raise FileNotFoundError(
            f"nothing matching {pattern} under /kaggle/input; is the dataset attached?"
        )
    return hit.parents[up - 1] if up else hit


CODE = find("raasta/__init__.py", 3)  # <code dataset>/src/raasta/__init__.py -> <code dataset>
sys.path.insert(0, str(CODE / "src") if (CODE / "src").exists() else str(CODE))

from huggingface_hub import hf_hub_download  # noqa: E402

from raasta.core.config import load_config  # noqa: E402
from raasta.training.convert import rdd2022  # noqa: E402
from raasta.training.train_detector import TrainSettings, train_detector  # noqa: E402

OUT = Path("/kaggle/working")
cfg = load_config(CODE / "configs")
manifests = rdd2022.convert(
    find("xmls", 4),
    OUT / "data",
    cfg,
    seed=0,
    background_fraction=0.1,
    link=False,
)
data = OUT / "data" / "model_a" / "data.yaml"
print("dataset", {k: sum(v.n_images.values()) for k, v in manifests.items()}, flush=True)

HF = hf_hub_download("dronefreak/rdd2022-yolov8s", "best.pt")
shutil.copy2(HF, OUT / "rdd2022_yolov8s_dronefreak.pt")

from ultralytics.data.utils import check_det_dataset  # noqa: E402

check_det_dataset(str(data))  # fail in seconds, not after the first epoch, if a path is wrong
results = {}
try:
    for name, init in (
        ("model_a_coco_init", "yolov8s.pt"),
        ("model_a_rdd_init", str(OUT / "rdd2022_yolov8s_dronefreak.pt")),
    ):
        results[name] = train_detector(
            TrainSettings(
                data=data,
                init_weights=init,
                out_dir=OUT / "out",
                run_name=name,
                imgsz=640,
                epochs=50,
                batch=32,
                time_hours=0.5,
            )
        )
        print(name, json.dumps(results[name]["test"]["overall"]), flush=True)
    shutil.copy2(
        OUT / "data" / "model_a" / "manifest.json", OUT / "out" / "dataset_manifest_model_a.json"
    )
    print("done", flush=True)
finally:  # keep the outputs small (weights, metrics, manifests), also after a failure
    shutil.rmtree(OUT / "data", ignore_errors=True)
    shutil.rmtree(OUT / "out" / "runs", ignore_errors=True)
