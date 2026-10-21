"""Kaggle script: time the detection step of an uploaded video, and check that a faster version gives the same boxes.

Input (private dataset ``raasta-speed-bench``): ``clip.mp4`` (the 3-minute NH-352 demo clip), ``weights/`` (the ONNX
exports, laid out as in ``data/weights``) and one or more ``code_<label>/`` folders, each a snapshot of ``src/`` and
``configs/``. Every code folder is run on the same frames on the same machine, one after the other, in its own process;
the phases are timed (model load, vehicles + privacy pass, blur, each detector, sign classifier) and the raw boxes are
saved. With two or more folders the first is the baseline and the others are compared with it box by box.
On a GPU kernel (nvidia-smi found) it installs onnxruntime-gpu and records which provider each model really runs on. Frames are deleted at the end.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/kaggle/working")
FRAMES = ROOT / "frames"
OUT = ROOT / "bench"
MAX_FRAMES = 200


def find(pattern: str) -> Path:
    hit = next(Path("/kaggle/input").rglob(pattern), None)
    if hit is None:
        raise FileNotFoundError(f"nothing matching {pattern} under /kaggle/input")
    return hit


def worker(code: Path, out: Path) -> None:
    sys.path.insert(0, str(code / "src"))
    import cv2  # noqa: F401

    try:  # loads the CUDA libraries that onnxruntime-gpu looks for
        import torch  # noqa: F401
    except ImportError:
        pass

    from raasta.core.config import load_config
    from raasta.models.batch_job import process_frames

    weights = find("clip.mp4").parent / "weights"
    files = {p.stem: p for p in sorted(FRAMES.glob("*.jpg"))}
    cfg = load_config(code / "configs")
    last: dict[str, float] = {}  # step -> time of its latest progress call, which comes after a batch finishes
    t0 = time.time()

    def tell(step: str, frac: float) -> None:
        last[step] = time.time() - t0

    out.mkdir(parents=True, exist_ok=True)
    try:  # the upload path (video_corridor.py) passes this once the code has it
        from raasta.models.registry import skippable_supplements

        extra = {"skip_roles": skippable_supplements(cfg, "video_gpx")}
    except ImportError:
        extra = {}
    manifest = process_frames(
        files, cfg, weights, out, bundle_manifest={"band": None},
        privacy_from_coco=0.2, privacy_engine="coco_person_vehicle", classify=True, onnx=True, progress=tell, **extra,
    )  # fmt: skip
    total = time.time() - t0
    final_detections(cfg, out, manifest, files)
    # seconds between one step's last progress call and the next one's: the work of that step (the first includes the
    # model load; "privacy" is the blur loop plus Model A, which has no progress call of its own)
    phases, prev = {}, 0.0
    for step, t in sorted(last.items(), key=lambda kv: kv[1]):
        phases[step] = round(t - prev, 1)
        prev = t
    phases["after last detector (classifier, writes)"] = round(total - prev, 1)
    shutil.rmtree(out / "blurred", ignore_errors=True)
    import onnxruntime as ort

    providers = {}
    for name, rel in (("coco", "coco/yolov8s.onnx"), ("model_b", "model_b/out/model_b_v1.onnx"), ("classifier_c", "classifier_c/out/classifier_c_v1.onnx")):
        providers[name] = ort.InferenceSession(str(weights / rel), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]).get_providers()[0]  # fmt: skip
    (out / "timing.json").write_text(json.dumps({"ort": ort.__version__, "ort_available": ort.get_available_providers(),
        "provider_if_asked_for_cuda": providers, "gpu_used": all(v == "CUDAExecutionProvider" for v in providers.values()),
        "gpu_name": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else None, **{
        "label": code.name, "frames": len(files), "total_s": round(total, 1), "phases_s": phases,
        "s_per_frame": round(total / max(1, len(files)), 3), "n_detections": manifest["n_detections"],
        "detectors": sorted(manifest["detectors"]), "cpu_count": os.cpu_count(),
    }}, indent=2))  # fmt: skip


def final_detections(cfg, out: Path, manifest: dict, files: dict) -> None:  # type: ignore[no-untyped-def]
    """What S03 makes of the raw boxes (thresholds, supplements, wide-box filter, vehicle mask, ids), without the
    bonnet cut (no camera geometry here): the table the rest of the pipeline sees."""
    import cv2
    import pandas as pd

    from raasta.models.registry import class_thresholds, detector_roles
    from raasta.stages import s03_detect as s3

    roles = detector_roles(cfg)
    entries = {r: cfg.models.supplements.get(r) or cfg.models.registry[r] for r in roles}
    h, w = cv2.imread(str(next(iter(files.values())))).shape[:2]
    sizes = pd.DataFrame({"image_id": list(files), "width": w, "height": h})
    raw = pd.read_parquet(out / "detections_raw.parquet")
    det = s3.select_detections(
        raw, {r: class_thresholds(r, cfg) for r in roles}, {r: entries[r].imgsz for r in roles},
        sizes, None, {r: entries[r].inference for r in roles},
    )  # fmt: skip
    skipped = frozenset(manifest.get("skipped_roles", []))
    det = s3.merge_supplements(det, cfg, "video_gpx", skipped) if skipped else s3.merge_supplements(det, cfg, "video_gpx")
    det = s3.drop_wide_boxes(det, {r: e.max_aspect for r, e in entries.items() if e.max_aspect})
    vm = cfg.models.vehicle_mask
    det, _ = s3.mask_vehicles(det, pd.read_parquet(out / "vehicles_raw.parquet"), vm)
    det = det.sort_values(["image_id", "model", "class_id", "score", "x1"], ascending=[True, True, True, False, True])
    det = det.reset_index(drop=True)
    det["det_id"] = [f"det_{k:07d}" for k in range(len(det))]
    crops = s3.attach_crop_labels(det, pd.read_parquet(out / "crop_labels_raw.parquet"))
    det.drop(columns=["raw_id"]).to_parquet(out / "final_detections.parquet")
    crops.drop(columns=["raw_id"], errors="ignore").to_parquet(out / "final_crop_labels.parquet")


def compare(base: Path, new: Path) -> dict:
    import pandas as pd

    a, b = pd.read_parquet(base / "detections_raw.parquet"), pd.read_parquet(new / "detections_raw.parquet")
    roles = sorted(set(a["model"]) & set(b["model"]))
    key = ["image_id", "model", "class_name"]
    rep: dict = {"roles_compared": roles, "roles_only_in_baseline": sorted(set(a["model"]) - set(b["model"]))}
    for r in roles:
        x = a[a["model"] == r].sort_values([*key, "x1", "y1"]).reset_index(drop=True)
        y = b[b["model"] == r].sort_values([*key, "x1", "y1"]).reset_index(drop=True)
        same_n = len(x) == len(y)
        d = float("nan")
        if same_n and len(x):
            d = float(max((x[c] - y[c]).abs().max() for c in ("score", "x1", "y1", "x2", "y2")))
        rep[r] = {"boxes_baseline": len(x), "boxes_new": len(y), "same_count": same_n, "max_abs_diff": d}
    for name in ("vehicles_raw.parquet", "privacy_boxes.parquet", "final_detections.parquet", "final_crop_labels.parquet"):
        x, y = pd.read_parquet(base / name), pd.read_parquet(new / name)
        try:
            pd.testing.assert_frame_equal(x.reset_index(drop=True), y.reset_index(drop=True), check_exact=True)
            same = True
        except AssertionError as e:
            try:  # GPU and CPU floats differ in the last bits: how far apart are they?
                pd.testing.assert_frame_equal(x.reset_index(drop=True), y.reset_index(drop=True), check_exact=False, rtol=1e-3, atol=1e-2)
                same = "not bit-identical, equal within rtol 1e-3 / atol 0.01"
            except AssertionError as e2:
                same = str(e2)[:300]
        rep[name] = {"rows_baseline": len(x), "rows_new": len(y), "identical": same}
    return rep


def main() -> None:
    gpu = shutil.which("nvidia-smi") is not None
    if gpu:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
    deps = ["onnxruntime-gpu==1.22.0" if gpu else "onnxruntime",  # 1.22 is built for CUDA 12; newer wheels need CUDA 13
             "ortools", "pyogrio", "geopandas", "typer", "python-dotenv", "httpx"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps], check=True)
    for code in sorted(find("clip.mp4").parent.glob("code_*")):  # fail in a minute, not after the long run
        subprocess.run([sys.executable, "-c", "import raasta.stages, raasta.models.batch_job"], check=True,
                       env={**os.environ, "PYTHONPATH": str(code / "src")})  # fmt: skip
    import cv2

    FRAMES.mkdir(parents=True, exist_ok=True)
    cap, n = cv2.VideoCapture(str(find("clip.mp4"))), 0
    while n < MAX_FRAMES:
        ok, img = cap.read()
        if not ok:
            break
        cv2.imwrite(str(FRAMES / f"f{n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        n += 1
    print("frames", n, flush=True)
    codes = sorted(p for p in find("clip.mp4").parent.glob("code_*") if p.is_dir())
    for code in codes:  # the unit tests that ship with a snapshot, when it has any
        if (code / "tests").is_dir():
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest"], check=True)
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-k", "skipping_unused", "tests/unit/test_video_and_supplements.py"],
                               cwd=code, env={**os.environ, "PYTHONPATH": str(code / "src")}, capture_output=True, text=True)  # fmt: skip
            print(code.name, "pytest:", r.stdout[-600:], r.stderr[-300:], flush=True)
    results = {}
    try:
        for code in codes:
            out = OUT / code.name
            subprocess.run([sys.executable, __file__, "--worker", str(code), str(out)], check=True)
            results[code.name] = json.loads((out / "timing.json").read_text())
            print(json.dumps(results[code.name]), flush=True)
        report: dict = {"timing": results}
        if len(codes) > 1:
            report["compare"] = {c.name: compare(OUT / codes[0].name, OUT / c.name) for c in codes[1:]}
        (OUT / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    finally:
        shutil.rmtree(FRAMES, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
