"""Kaggle script: the three supplementary detectors (ADR-017), plus ONNX copies of every model for CPU inference.

- surface (ravelling, patch) from Attain (Mendeley, CC BY 4.0), 640 px;
- delineator from AHRV (Zenodo, CC BY 4.0), 1280 px (delineator posts are small);
- barrier (crash_barrier) from the ROD obstacle set's "Guard rail" boxes (Hugging Face, MIT), 640 px.
Each learns only classes that its dataset labels in every image. All three are downloaded here from public,
login-free endpoints. The NH-48 bundle (Models A, B, C) is attached only to export ONNX copies of them.
Hard time cap per model; ends when done.
"""

import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics", "huggingface_hub"], check=True
)


def find(pattern: str, up: int = 0) -> Path:
    hit = next(Path("/kaggle/input").rglob(pattern), None)
    if hit is None:
        raise FileNotFoundError(
            f"nothing matching {pattern} under /kaggle/input; is the dataset attached?"
        )
    return hit.parents[up - 1] if up else hit


CODE = find("raasta/__init__.py", 3)
sys.path.insert(0, str(CODE / "src") if (CODE / "src").exists() else str(CODE))

from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import httpx  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402

from raasta.core.config import load_config  # noqa: E402
from raasta.training.convert.open_sets import (  # noqa: E402
    AHRV_URL,
    ROD_REPO,
    convert_barrier,
    convert_delineator,
    convert_surface,
    download_attain,
    rod_files_to_fetch,
)
from raasta.training.train_detector import TrainSettings, train_detector  # noqa: E402

OUT = Path("/kaggle/working")
TMP = Path("/tmp/open")
cfg = load_config(CODE / "configs")
client = httpx.Client(timeout=180, follow_redirects=True)


def get(url: str) -> bytes:
    for attempt in range(5):
        try:
            r = client.get(url)
            r.raise_for_status()
            return r.content
        except Exception:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def train(name: str, data: Path, imgsz: int, epochs: int, hours: float, batch: int) -> None:
    check_det_dataset(str(data))
    r = train_detector(
        TrainSettings(
            data=data,
            init_weights="yolov8s.pt",
            out_dir=OUT / "out",
            run_name=f"supp_{name}_v1",
            imgsz=imgsz,
            epochs=epochs,
            batch=batch,
            patience=20,
            time_hours=hours,
            workers=4,
        )
    )
    print(
        name,
        "test",
        json.dumps(r["test"]["overall"]),
        json.dumps(r["test"]["per_class"]),
        flush=True,
    )
    onnx = YOLO(str(OUT / "out" / f"supp_{name}_v1.pt")).export(
        format="onnx", imgsz=imgsz, dynamic=True, simplify=True
    )
    if Path(onnx).resolve() != (OUT / "out" / f"supp_{name}_v1.onnx").resolve():  # the export may already write it there
        shutil.copy2(onnx, OUT / "out" / f"supp_{name}_v1.onnx")


results: dict[str, str] = {}
try:
    (OUT / "out").mkdir(parents=True, exist_ok=True)
    # 1. surface: Attain
    try:
        print("attain files", download_attain(TMP / "attain", get), flush=True)
        m = convert_surface(TMP / "attain", TMP / "ds_surface", cfg)
        print("surface dataset", m.n_images, m.boxes_per_class, flush=True)
        train("surface", TMP / "ds_surface" / "data.yaml", 640, 120, 0.8, 32)
        results["surface"] = "ok"
    except Exception as e:  # one dataset failing must not lose the others
        results["surface"] = f"failed: {e!r}"
        print("surface failed", repr(e), flush=True)
    # 2. delineator: AHRV
    try:
        z = TMP / "ahrv.zip"
        TMP.mkdir(parents=True, exist_ok=True)
        subprocess.run(["wget", "-q", "-O", str(z), AHRV_URL], check=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(TMP / "ahrv")
        z.unlink()
        m = convert_delineator(
            next((TMP / "ahrv").rglob("train")).parent, TMP / "ds_delineator", cfg
        )
        print("delineator dataset", m.n_images, m.boxes_per_class, flush=True)
        train("delineator", TMP / "ds_delineator" / "data.yaml", 1280, 80, 1.2, 8)
        results["delineator"] = "ok"
    except Exception as e:
        results["delineator"] = f"failed: {e!r}"
        print("delineator failed", repr(e), flush=True)
    # 3. barrier: ROD "Guard rail"
    try:
        rod = TMP / "rod"
        hf_hub_download(ROD_REPO, "data.yaml", repo_type="dataset", local_dir=rod)
        snapshot_download(
            ROD_REPO,
            repo_type="dataset",
            local_dir=rod,
            allow_patterns=["*/labels/*.txt"],
            max_workers=16,
        )
        texts = {str(p.relative_to(rod)): p.read_text() for p in rod.glob("*/labels/*.txt")}
        wanted = {
            f"{lab.split('/')[0]}/images/{lab.split('/')[2][:-4]}"
            for lab in rod_files_to_fetch(texts, guard_rail_id=13, background_every=20)
        }
        files = [
            f
            for f in HfApi().list_repo_files(ROD_REPO, repo_type="dataset")
            if f.rsplit(".", 1)[0] in wanted
        ]
        with ThreadPoolExecutor(16) as pool:
            list(
                pool.map(
                    lambda f: hf_hub_download(ROD_REPO, f, repo_type="dataset", local_dir=rod),
                    files,
                )
            )
        print("rod images fetched", len(files), "of", len(wanted), flush=True)
        for p in rod.glob(
            "*/labels/*.txt"
        ):  # labels whose image was not fetched are not part of this set
            if not any(
                (p.parent.parent / "images" / f"{p.stem}{e}").exists()
                for e in (".jpg", ".jpeg", ".png")
            ):
                p.unlink()
        m = convert_barrier(rod, TMP / "ds_barrier", cfg)
        print("barrier dataset", m.n_images, m.boxes_per_class, flush=True)
        train("barrier", TMP / "ds_barrier" / "data.yaml", 640, 80, 0.8, 32)
        results["barrier"] = "ok"
    except Exception as e:
        results["barrier"] = f"failed: {e!r}"
        print("barrier failed", repr(e), flush=True)
    # 4. ONNX copies of the registered models (CPU inference for uploaded videos)
    try:
        bundle = find("bundle_manifest.json", 1)
        man = json.loads((bundle / "bundle_manifest.json").read_text())
        sizes = {"A": 640, "B": 960, "C": 128}
        for role, w in man["weights"].items():
            exp = YOLO(str(bundle / "weights" / w["path"])).export(
                format="onnx", imgsz=sizes[role], dynamic=True, simplify=True
            )
            shutil.copy2(exp, OUT / "out" / f"{Path(w['path']).stem}.onnx")
        results["onnx"] = "ok"
    except Exception as e:
        results["onnx"] = f"failed: {e!r}"
        print("onnx failed", repr(e), flush=True)
    (OUT / "out" / "supplements_status.json").write_text(json.dumps(results, indent=2))
    print("done", results, flush=True)
finally:
    shutil.rmtree(OUT / "out" / "runs", ignore_errors=True)
    shutil.rmtree(TMP, ignore_errors=True)
