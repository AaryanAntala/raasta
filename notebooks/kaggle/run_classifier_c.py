"""Kaggle script: build MTSD sign-type crops and train Classifier C (sign type). Ends when done; hard time cap.

Test = MTSD's validation images (never seen in training or checkpoint choice). Flips are off (curve left/right).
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

from raasta.training.convert.sign_crops import build  # noqa: E402
from raasta.training.train_detector import TrainSettings, train_classifier  # noqa: E402

OUT = Path("/kaggle/working")
MTSD = next(p.parent.parent for p in Path("/kaggle/input").rglob("valid/_annotations.coco.json"))
try:
    m = build(MTSD, OUT / "crops", seed=0, cap_train=2500, cap_val=300, min_train=400)
    print(
        "crops",
        json.dumps(m.counts),
        "oversampled",
        m.oversampled,
        "unreadable",
        m.unreadable_images,
        flush=True,
    )
    res = train_classifier(
        TrainSettings(
            data=OUT / "crops", init_weights="yolov8s-cls.pt", out_dir=OUT / "out", run_name="classifier_c_v1",
            imgsz=128, epochs=40, batch=128, patience=10, time_hours=0.6, workers=4,
        )
    )  # fmt: skip
    print(
        "test", json.dumps({k: res["test"][k] for k in ("accuracy", "macro_f1", "n")}), flush=True
    )
    shutil.copy2(
        OUT / "crops" / "manifest.json", OUT / "out" / "dataset_manifest_classifier_c.json"
    )
    print("done", flush=True)
finally:
    shutil.rmtree(OUT / "crops", ignore_errors=True)
    shutil.rmtree(OUT / "out" / "runs", ignore_errors=True)
