"""AWS GPU job (ADR-022): crash barrier and drain-inlet detector from Mapillary Vistas + the distilled labels, then a
patch detector from SVRDD. Runs on a g4dn.xlarge started by ``notebooks/aws/launch.py``; no secrets are in this file
(the Vistas links arrive as a file, results leave through time-limited upload links).

    python job.py vistas   # download both Vistas zips, build the YOLO dataset under /data/ds_barrier
    python job.py barrier  # train it
    python job.py patch    # SVRDD patch dataset + training
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

DATA = Path("/data")
OUT = Path("/data/out")
TARGETS = {  # Vistas class name -> our class
    "construction--barrier--guard-rail": "crash_barrier",
    "construction--barrier--concrete-block": "crash_barrier",
    "construction--barrier--road-median": "crash_barrier",
    "object--catch-basin": "drain",
}
CLASSES = ["crash_barrier", "drain"]
MIN_SIDE = 0.012
MAX_SIDE_PX = 1280
PER_SPLIT = {"training": 7000, "validation": 1500}


def log(*a: object) -> None:
    print(*a, flush=True)


def instance_boxes(
    inst: np.ndarray, class_ids: dict[int, str]
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Boxes (fractions of the image) of the instances of the wanted classes in a Vistas instance mask, where a
    pixel value is ``class_id * 256 + instance_index``."""
    h, w = inst.shape[:2]
    out = []
    cls = inst // 256
    for cid, name in class_ids.items():
        sel = cls == cid
        if not sel.any():
            continue
        for v in np.unique(inst[sel]):
            ys, xs = np.where(inst == v)
            x1, x2, y1, y2 = xs.min() / w, (xs.max() + 1) / w, ys.min() / h, (ys.max() + 1) / h
            if x2 - x1 >= MIN_SIDE and y2 - y1 >= MIN_SIDE:
                out.append((name, (float(x1), float(y1), float(x2), float(y2))))
    return out


def yolo_line(name: str, b: tuple[float, float, float, float]) -> str:
    x1, y1, x2, y2 = b
    return (
        f"{CLASSES.index(name)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
    )


def _one(args: tuple[str, str, dict[int, str]]):  # type: ignore[no-untyped-def]
    stem, path, class_ids = args
    inst = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if inst is None or inst.ndim != 2:
        return stem, None
    return stem, instance_boxes(inst.astype(np.int64), class_ids)


def vistas() -> None:
    from multiprocessing import Pool

    zdir = DATA / "zips"
    zdir.mkdir(parents=True, exist_ok=True)
    urls = [u.strip() for u in Path("/data/vistas_urls.txt").read_text().splitlines() if u.strip()]

    def fetch(i: int, u: str) -> None:
        for attempt in range(
            8
        ):  # resume where the last attempt stopped; the CDN drops long HTTP/2 streams
            rc = subprocess.call(
                [
                    "curl",
                    "-sSL",
                    "--http1.1",
                    "-C",
                    "-",
                    "--retry",
                    "5",
                    "--retry-all-errors",
                    "-o",
                    str(zdir / f"v{i}.zip"),
                    u,
                ]
            )
            if rc == 0:
                return
            log("download", i, "attempt", attempt, "curl exit", rc)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda t: fetch(*t), enumerate(urls)))
    log("downloaded", {p.name: p.stat().st_size for p in zdir.glob("*.zip")})
    chosen, config = None, None
    for z in sorted(zdir.glob("*.zip")):
        try:
            zf = zipfile.ZipFile(z)
            names = zf.namelist()
        except zipfile.BadZipFile as exc:
            log("skipping", z.name, repr(exc))
            continue
        cfgs = [n for n in names if n.endswith(".json") and "config" in os.path.basename(n).lower()]
        log(z.name, len(names), cfgs[:3], names[:4])
        if cfgs and (chosen is None or "v2" in cfgs[0]):
            chosen, config = z, (zf, cfgs[0], names)
    assert chosen and config, "no Vistas config file found"
    zf, cfg_name, names = config
    labels = json.loads(zf.read(cfg_name))["labels"]
    class_ids = {i: TARGETS[lab["name"]] for i, lab in enumerate(labels) if lab["name"] in TARGETS}
    log("using", chosen.name, cfg_name, "target ids", class_ids)
    assert class_ids, "none of the target classes is in the config"
    by_split: dict[str, dict[str, dict[str, str]]] = {}
    for n in names:
        parts = n.split("/")
        split = next((s for s in ("training", "validation") if s in parts), None)
        if not split:
            continue
        stem = Path(n).stem
        if "instances" in parts and n.endswith(".png"):
            by_split.setdefault(split, {}).setdefault(stem, {})["inst"] = n
        elif "images" in parts and n.lower().endswith(".jpg"):
            by_split.setdefault(split, {}).setdefault(stem, {})["img"] = n
    rng = random.Random(0)
    root = DATA / "ds_barrier"
    stats: dict[str, object] = {"zip": chosen.name, "config": cfg_name}
    for split, items in by_split.items():
        both = sorted(s for s, d in items.items() if "inst" in d and "img" in d)
        rng.shuffle(both)
        both = both[: PER_SPLIT[split]]
        tmp = DATA / "tmp_inst"
        shutil.rmtree(tmp, ignore_errors=True)
        jobs = []
        for s in both:
            zf.extract(items[s]["inst"], tmp)
            jobs.append((s, str(tmp / items[s]["inst"]), class_ids))
        with Pool(4) as pool:
            boxes = dict(pool.map(_one, jobs, chunksize=16))
        shutil.rmtree(tmp, ignore_errors=True)
        pos = [s for s in both if boxes.get(s)]
        neg = [s for s in both if boxes.get(s) == []][: max(50, len(pos) // 8)]
        log(split, "images read", len(both), "with a target", len(pos), "negatives kept", len(neg))
        n_box = {c: 0 for c in CLASSES}
        for s in pos + neg:
            half = (
                "val"
                if split == "validation" and int(s[-1], 36) % 2 == 0
                else ("test" if split == "validation" else "train")
            )
            zf.extract(items[s]["img"], DATA / "tmp_img")
            im = cv2.imread(str(DATA / "tmp_img" / items[s]["img"]))
            h, w = im.shape[:2]
            if max(h, w) > MAX_SIDE_PX:
                k = MAX_SIDE_PX / max(h, w)
                im = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            (root / "images" / half).mkdir(parents=True, exist_ok=True)
            (root / "labels" / half).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(root / "images" / half / f"vis_{s}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            (root / "labels" / half / f"vis_{s}.txt").write_text(
                "\n".join(yolo_line(n, b) for n, b in boxes[s])
            )
            for n, _ in boxes[s]:
                n_box[n] += 1
            os.remove(DATA / "tmp_img" / items[s]["img"])
        stats[split] = {"images": len(pos) + len(neg), "boxes": n_box}
    # the distilled Mapillary labels join the training split (their held-out areas stay validation)
    md = DATA / "mapdistill"
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            (root / sub / split).mkdir(parents=True, exist_ok=True)
            for f in (md / sub / split).glob("*"):
                shutil.copy2(f, root / sub / split / f.name)
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: crash_barrier\n  1: drain\n"
    )
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "vistas_stats.json").write_text(json.dumps(stats, indent=2))
    log(json.dumps(stats))
    shutil.rmtree(zdir, ignore_errors=True)


def train(data: Path, name: str, imgsz: int, epochs: int, hours: float, batch: int) -> None:
    from ultralytics import YOLO

    m = YOLO("yolov8s.pt")
    m.train(data=str(data), imgsz=imgsz, epochs=epochs, batch=batch, patience=12, time=hours, seed=0, workers=4,
            project=str(OUT / "runs"), name=name, exist_ok=True, plots=False, verbose=False)  # fmt: skip
    best = OUT / "runs" / name / "weights" / "best.pt"
    final = YOLO(str(best))
    metrics = {}
    for split in ("val", "test"):
        try:
            r = final.val(
                data=str(data),
                split=split,
                imgsz=imgsz,
                batch=batch,
                conf=0.001,
                iou=0.6,
                verbose=False,
                plots=False,
            )
            metrics[split] = {
                n: {
                    "precision": float(r.box.p[i]),
                    "recall": float(r.box.r[i]),
                    "ap50": float(r.box.ap50[i]),
                }
                for i, n in enumerate(r.names.values())
                if i < len(r.box.p)
            }
        except Exception as exc:  # an empty split must not lose the weights
            metrics[split] = {"error": repr(exc)}
    shutil.copy2(best, OUT / f"{name}.pt")
    try:
        onnx = YOLO(str(best)).export(format="onnx", imgsz=imgsz, dynamic=True, simplify=True)
        shutil.copy2(onnx, OUT / f"{name}.onnx")
    except Exception as exc:
        log("onnx export failed", repr(exc))
    (OUT / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    log(name, json.dumps(metrics))


def svrdd() -> Path:
    z = DATA / "svrdd.zip"
    subprocess.run(
        [
            "curl",
            "-sSL",
            "--retry",
            "5",
            "-o",
            str(z),
            "https://zenodo.org/api/records/10100129/files/SVRDD_YOLO.zip/content",
        ],
        check=True,
    )
    subprocess.run(["unzip", "-q", "-o", str(z), "-d", str(DATA / "svrdd_raw")], check=True)
    z.unlink()
    root = next((DATA / "svrdd_raw").glob("SVRDD_YOLO"))
    ds = DATA / "ds_patch"
    n_pos = 0
    for district in sorted(p for p in root.iterdir() if p.is_dir()):
        split = {"Fengtai": "val", "Dongcheng": "test"}.get(district.name, "train")
        (ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in sorted((district / "images").glob("*.jpg")):
            lab = district / "labels" / f"{img.stem}.txt"
            lines = []
            for ln in lab.read_text().splitlines() if lab.exists() else []:
                p = ln.split()
                if len(p) == 5 and int(p[0]) in (
                    5,
                    6,
                ):  # longitudinal and transverse patch (0 and 1 are cracks, 4 manholes)
                    lines.append("0 " + " ".join(p[1:]))
            n_pos += bool(lines)
            shutil.copy2(img, ds / "images" / split / f"{district.name}_{img.name}")
            (ds / "labels" / split / f"{district.name}_{img.stem}.txt").write_text("\n".join(lines))
    shutil.rmtree(DATA / "svrdd_raw", ignore_errors=True)
    log("svrdd images with patches", n_pos)
    (ds / "data.yaml").write_text(
        f"path: {ds}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: patch\n"
    )
    return ds / "data.yaml"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "vistas":
        vistas()
    elif cmd == "barrier":
        train(DATA / "ds_barrier" / "data.yaml", "barrier_v2", 960, 40, 1.5, 16)
    elif cmd == "patch":
        train(svrdd(), "patch_v1", 1024, 40, 1.2, 16)
    else:
        sys.exit(f"unknown command {cmd}")
