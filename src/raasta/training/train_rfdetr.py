"""Train, export and evaluate one RF-DETR detector (Roboflow, Apache 2.0; commercial rebuild plan).

``train_rfdetr`` fine-tunes an Apache-licensed RF-DETR size (Nano, Small, Medium or Large; the PML-licensed sizes are
refused) from its COCO weights on a YOLO-format dataset written by ``training/convert`` (``data.yaml`` with
``images/<split>`` and ``labels/<split>``), keeps the checkpoint RF-DETR selects on the validation split, and then:

1. exports it to ONNX at the training resolution and records the output-slot layout in the file
   (``models/rfdetr_onnx.py`` refuses a file without it);
2. checks on validation frames that the ONNX file gives the same detections as the PyTorch network for the input
   ``RfdetrOnnxDetector`` builds (RF-DETR's own validation transform), and stops if it does not;
3. evaluates the ONNX detector, the way the app runs it, on the validation and test splits and on any extra
   ``(name, dataset, split)`` sets with ``training/evaluate.py``.

It writes ``<run>.pth`` (with its sha256), ``<run>.onnx``, ``<run>_metrics.json`` and ``<run>_manifest.json`` (dataset
manifest, settings, library versions, GPU, timing) into ``out_dir``. The training libraries are imported inside the
functions that need them.
"""

from __future__ import annotations

import json
import platform
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from raasta.training.convert.common import sha256_file
from raasta.training.evaluate import dataset_classes, evaluate_detector, read_split

#: Apache-2.0 RF-DETR detection sizes. XL and 2XL (``rfdetr_plus``) are PML-licensed and never used.
VARIANTS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}
APACHE = "Apache-2.0"
PARITY_THRESHOLD = 0.05  # detections at and above this score are compared between PyTorch and ONNX
PARITY_MIN_IOU = 0.99
PARITY_MAX_SCORE_GAP = 0.005
#: Detections at or above this score must match exactly. Weaker ones may differ, within PARITY_MAX_WEAK_SHARE: RF-DETR
#: picks its queries from near-tied encoder proposals, a rounding-level difference can swap one, and the queries then
#: attend to a slightly different set, which moves weak boxes and their scores (measured on COCO-pretrained Medium:
#: 14 of 1,493 detections under 0.2 differed, none of 278 at 0.2 or more). The app's thresholds lie between 0.2 and
#: 0.4, so a detection near one of them can flip as it would under any rounding change; the share cap bounds that.
PARITY_STRICT_SCORE = 0.3
PARITY_MAX_WEAK_SHARE = 0.02  # of all compared detections


class ParityError(RuntimeError):
    """The ONNX export does not reproduce the PyTorch model's detections."""


@dataclass
class RfdetrSettings:
    data: Path  # dataset root holding data.yaml
    out_dir: Path
    run_name: str
    variant: str = "small"
    resolution: int = 640
    epochs: int = 50
    #: images per step, or "auto": the largest batch that fits, accumulated to an effective 16
    batch_size: int | str = "auto"
    grad_accum_steps: int = 1
    lr: float = 1e-4
    lr_encoder: float = 1.5e-4
    weight_decay: float = 1e-4
    #: epochs without a validation mAP gain before stopping; None trains every epoch
    early_stopping_patience: int | None = 10
    seed: int = 0
    workers: int = 4
    #: app thresholds per class for the "operating" precision and recall in the metrics
    operating: dict[str, float] = field(default_factory=dict)
    #: further evaluations: (name, dataset root, split)
    eval_sets: list[tuple[str, Path, str]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)  # passed to RFDETR.train as is


def model_class(variant: str) -> Any:
    import rfdetr

    if variant not in VARIANTS:
        raise ValueError(
            f"RF-DETR size {variant!r} is not one of the Apache-2.0 sizes {sorted(VARIANTS)}"
        )
    return getattr(rfdetr, VARIANTS[variant])


def check_licence(model: Any) -> None:
    licence = getattr(model.model_config, "license", None)
    if licence != APACHE:
        raise ValueError(
            f"{type(model).__name__} is licensed {licence!r}, not {APACHE}; it cannot be shipped"
        )


def environment() -> dict[str, Any]:
    import onnxruntime
    import rfdetr
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "rfdetr": getattr(rfdetr, "__version__", None) or _dist_version("rfdetr"),
        "onnxruntime": onnxruntime.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _dist_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def export_onnx(
    checkpoint: Path, variant: str, resolution: int, classes: Sequence[str], dst: Path
) -> Path:
    """Export ``checkpoint`` to ``dst`` (ONNX, batch 1, ``resolution`` square) with Raasta's slot metadata."""
    model = model_class(variant).from_checkpoint(str(checkpoint), resolution=resolution)
    if list(model.class_names) != list(classes):
        raise ValueError(
            f"checkpoint classes {model.class_names} differ from the dataset classes {list(classes)}"
        )
    # fine-tuned heads have one slot per class and a final background slot
    return _export(model, [*classes, None], resolution, dst)


def coco_slot_names(n_slots: int) -> list[str | None]:
    """Slot layout of RF-DETR's COCO head: slot ``i`` is COCO category id ``i``; unused ids are ``None``."""
    from rfdetr.assets.coco_classes import COCO_CLASSES

    if max(COCO_CLASSES) >= n_slots:
        raise ValueError(f"a {n_slots}-slot head cannot hold COCO category id {max(COCO_CLASSES)}")
    return [COCO_CLASSES.get(i) for i in range(n_slots)]


def coco_model(variant: str, resolution: int) -> Any:
    """RF-DETR with Roboflow's released COCO weights (no fine-tuning), at ``resolution``."""
    return model_class(variant)(resolution=resolution)


def export_coco(variant: str, resolution: int, dst: Path) -> Path:
    """Export the COCO-pretrained ``variant`` (80 COCO classes, COCO's category-id slot layout) to ``dst``."""
    return _export(coco_model(variant, resolution), None, resolution, dst)


def _export(
    model: Any, slot_names: Sequence[str | None] | None, resolution: int, dst: Path
) -> Path:
    """ONNX export of a loaded RF-DETR with its slot layout (``None``: COCO's) in the metadata."""
    import onnx

    from raasta.models.rfdetr_onnx import RfdetrMeta

    check_licence(model)
    tmp = dst.parent / f"{dst.stem}_export"
    shutil.rmtree(tmp, ignore_errors=True)
    exported = Path(model.export(output_dir=str(tmp), format="onnx", opset_version=17, batch_size=1,
                                 dynamic_batch=False, verbose=False))  # fmt: skip
    m = onnx.load(str(exported))
    outputs = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in m.graph.output}
    if set(outputs) != {"dets", "labels"}:
        raise ValueError(f"unexpected ONNX outputs {outputs}")
    n_slots = outputs["labels"][-1]
    slots = coco_slot_names(n_slots) if slot_names is None else list(slot_names)
    if n_slots != len(slots):
        raise ValueError(f"the export has {n_slots} class slots for a layout of {len(slots)}")
    num_select = int(getattr(model.model_config, "num_select", 300))
    meta = RfdetrMeta(slots, resolution, num_select)
    del m.metadata_props[:]  # replaced as a whole, so a re-export never keeps stale keys
    for k, v in meta.to_props().items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst))
    shutil.rmtree(tmp, ignore_errors=True)
    return dst


def check_parity(
    checkpoint: Path, variant: str, resolution: int, onnx_path: Path, images: Sequence[Path]
) -> dict[str, Any]:
    """Run the PyTorch network (CPU, float32) and the ONNX file on the same pre-processed frames and compare the
    detections both give at ``PARITY_THRESHOLD`` (``compare_detections``); raises ``ParityError`` on a mismatch.

    Raw outputs are not compared query by query: RF-DETR picks its 300 queries from the encoder's top-scoring
    proposals, and rounding-level differences reorder near-tied, low-scoring ones between the two runtimes.
    """
    model = model_class(variant).from_checkpoint(str(checkpoint), resolution=resolution)
    return _parity(model, onnx_path, images)


def check_coco_parity(
    variant: str, resolution: int, onnx_path: Path, images: Sequence[Path]
) -> dict[str, Any]:
    """``check_parity`` for an ``export_coco`` file against the COCO-pretrained network."""
    return _parity(coco_model(variant, resolution), onnx_path, images)


def export_coco_checked(
    variant: str, resolution: int, out_dir: Path, parity_images: Sequence[Path]
) -> dict[str, Any]:
    """Copy Roboflow's COCO weights of ``variant`` into ``out_dir``, export them at ``resolution``, check parity on
    ``parity_images`` and write ``rfdetr_<variant>_coco_<resolution>_manifest.json`` next to the ONNX file."""
    stem = f"rfdetr_{variant}_coco_{resolution}"
    model = coco_model(variant, resolution)
    check_licence(model)
    src = Path(str(model.model_config.pretrain_weights))
    pth = out_dir / src.name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not pth.exists():
        shutil.copy2(src, pth)
    onnx_path = _export(model, None, resolution, out_dir / f"{stem}.onnx")
    parity = check_coco_parity(variant, resolution, onnx_path, parity_images)
    manifest = {
        "variant": variant,
        "resolution": resolution,
        "licence": APACHE,
        "weights": pth.name,
        "weights_sha256": sha256_file(pth),
        "onnx": onnx_path.name,
        "onnx_sha256": sha256_file(onnx_path),
        "parity": parity,
        "environment": environment(),
    }
    (out_dir / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _parity(torch_model: Any, onnx_path: Path, images: Sequence[Path]) -> dict[str, Any]:
    import cv2
    import onnxruntime as ort
    import torch

    from raasta.models.rfdetr_onnx import RfdetrOnnxDetector, decode, preprocess, slot_classes

    module = torch_model.model.model.to("cpu").float().eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    classes = slot_classes(session)
    det = RfdetrOnnxDetector(
        "parity", onnx_path, classes, "parity", default_conf=0.5, max_det=300, session=session
    )
    thr = dict.fromkeys(classes, PARITY_THRESHOLD)
    report: dict[str, Any] = {
        "images": len(images),
        "detections": 0,
        "weak_unpaired": 0,
        "worst_iou": 1.0,
        "worst_score_gap": 0.0,
    }
    for path in images:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"cannot read image {path}")
        with torch.no_grad():
            out = module(torch.from_numpy(preprocess(bgr, det.imgsz)))
        boxes, logits = (
            (out[0], out[1]) if isinstance(out, tuple) else (out["pred_boxes"], out["pred_logits"])
        )
        h, w = bgr.shape[:2]
        ref = decode(
            boxes[0].numpy(), logits[0].numpy(), det.meta.slot_names, thr, det.meta.num_select, w, h
        )
        ob, ol = det.raw(bgr)
        ours = decode(ob, ol, det.meta.slot_names, thr, det.meta.num_select, w, h)
        try:
            n, iou, gap, weak = compare_detections(ref, ours)
        except ParityError as exc:
            raise ParityError(f"{path.name}: {exc}") from exc
        report["detections"] += n
        report["weak_unpaired"] += weak
        report["worst_iou"] = min(report["worst_iou"], iou)
        report["worst_score_gap"] = max(report["worst_score_gap"], gap)
    total = report["detections"] + report["weak_unpaired"]
    if total and report["weak_unpaired"] > PARITY_MAX_WEAK_SHARE * total:
        raise ParityError(
            f"{report['weak_unpaired']} of {total} weak detections differ between the runtimes "
            f"(at most {PARITY_MAX_WEAK_SHARE:.0%} may)"
        )
    return report


Hit = tuple[str, float, tuple[float, float, float, float]]


def compare_detections(ref: Sequence[Hit], ours: Sequence[Hit]) -> tuple[int, float, float, int]:
    """Pair two runtimes' detections of one image; returns ``(pairs, worst IoU, worst score gap, weak unpaired)``.

    Each reference detection, best first, takes the unpaired detection of the same class that overlaps it most. A pair
    needs IoU >= ``PARITY_MIN_IOU`` and a score gap <= ``PARITY_MAX_SCORE_GAP``. Every detection scoring
    ``PARITY_STRICT_SCORE`` or more in either runtime must be paired this way. Weaker ones may go unpaired: they are
    counted, and ``_parity`` caps their share.
    """
    free = list(ours)
    worst_iou, worst_gap, pairs, weak = 1.0, 0.0, 0, 0
    unpaired: list[Hit] = []
    for cls, score, box in sorted(ref, key=lambda d: -d[1]):
        cands = [(_iou(box, b), i) for i, (c, _, b) in enumerate(free) if c == cls]
        best = max(cands, default=(0.0, -1))
        if best[0] < PARITY_MIN_IOU:
            unpaired.append((cls, score, box))
            continue
        s2 = free[best[1]][1]
        if abs(score - s2) > PARITY_MAX_SCORE_GAP:
            if max(score, s2) >= PARITY_STRICT_SCORE:
                raise ParityError(f"{cls} scores {score:.4f} (PyTorch) against {s2:.4f} (ONNX)")
            unpaired.append((cls, score, box))
            continue
        free.pop(best[1])
        worst_iou, worst_gap, pairs = (
            min(worst_iou, best[0]),
            max(worst_gap, abs(score - s2)),
            pairs + 1,
        )
    for cls, score, _ in unpaired + free:
        if score >= PARITY_STRICT_SCORE:
            raise ParityError(
                f"a {cls} detection scoring {score:.4f} has no partner in the other runtime"
            )
        weak += 1
    return pairs, worst_iou, worst_gap, weak


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_onnx(
    onnx_path: Path, classes: Sequence[str], sets: Sequence[tuple[str, Path, str]], operating: Mapping[str, float],
    providers: Sequence[str] | None = None, tell: Callable[[str], None] = print,
) -> dict[str, Any]:  # fmt: skip
    """``training/evaluate.py`` metrics of the ONNX detector on each ``(name, dataset, split)``."""
    import onnxruntime as ort

    from raasta.models.onnx_backend import providers as default_providers
    from raasta.models.rfdetr_onnx import RfdetrOnnxDetector

    session = ort.InferenceSession(str(onnx_path), providers=list(providers or default_providers()))
    det = RfdetrOnnxDetector(
        "eval", onnx_path, list(classes), "eval", default_conf=0.25, max_det=300, session=session
    )
    out = {}
    for name, root, split in sets:
        t0 = time.time()
        out[name] = evaluate_detector(
            det, root, split, {c: operating.get(c, 0.25) for c in classes}
        )
        tell(f"{name}: AP50 {out[name]['overall']['ap50']:.3f} ({time.time() - t0:.0f} s)")
    return out


def train_rfdetr(s: RfdetrSettings, tell: Callable[[str], None] = print) -> dict[str, Any]:
    """Train, export, check and evaluate; returns the metrics document."""
    classes = dataset_classes(s.data)
    s.out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = s.out_dir / "runs" / s.run_name
    started = time.time()
    model = model_class(s.variant)(resolution=s.resolution)
    check_licence(model)
    train_kwargs: dict[str, Any] = {
        "dataset_dir": str(s.data), "output_dir": str(run_dir), "epochs": s.epochs, "batch_size": s.batch_size,
        "grad_accum_steps": s.grad_accum_steps, "lr": s.lr, "lr_encoder": s.lr_encoder,
        "weight_decay": s.weight_decay, "seed": s.seed, "num_workers": s.workers, "run_test": False,
        "tensorboard": False, "progress_bar": "tqdm", "class_names": classes,
    }  # fmt: skip
    if s.early_stopping_patience is not None:
        train_kwargs.update(early_stopping=True, early_stopping_patience=s.early_stopping_patience)
    train_kwargs.update(s.extra)
    model.train(**train_kwargs)
    best = run_dir / "checkpoint_best_total.pth"
    if not best.exists():
        raise FileNotFoundError(f"training produced no checkpoint_best_total.pth at {best}")
    return finalize(s, best, time.time() - started, tell)


def finalize(
    s: RfdetrSettings,
    best: Path,
    trained_s: float | None = None,
    tell: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Steps 1-3 of the module docstring for checkpoint ``best`` (also for a run stopped before its last epoch,
    whose best checkpoint so far is ``checkpoint_best_ema.pth`` or ``checkpoint_best_regular.pth``)."""
    classes = dataset_classes(s.data)
    started = time.time()
    weights = s.out_dir / f"{s.run_name}.pth"
    shutil.copy2(best, weights)
    digest = sha256_file(weights)
    (s.out_dir / f"{s.run_name}.pth.sha256").write_text(digest + "\n")
    onnx_path = export_onnx(
        weights, s.variant, s.resolution, classes, s.out_dir / f"{s.run_name}.onnx"
    )
    val_images = [g.path for g in read_split(s.data, "val")]
    stride = max(1, len(val_images) // 40)
    parity = check_parity(weights, s.variant, s.resolution, onnx_path, val_images[::stride][:40])
    tell(f"ONNX parity: {parity}")
    sets = [("val", s.data, "val"), ("test", s.data, "test"), *s.eval_sets]
    metrics: dict[str, Any] = {
        "run": s.run_name, "variant": s.variant, "resolution": s.resolution, "classes": classes,
        "parity": parity, **evaluate_onnx(onnx_path, classes, sets, s.operating, tell=tell),
    }  # fmt: skip
    data_manifest = s.data / "manifest.json"
    manifest = {
        "run": s.run_name,
        "checkpoint": best.name,
        "weights_sha256": digest,
        "onnx_sha256": sha256_file(onnx_path),
        "init_weights": f"{VARIANTS[s.variant]} COCO checkpoint (rfdetr package default, {APACHE})",
        "dataset_manifests": [json.loads(data_manifest.read_text(encoding="utf-8"))]
        if data_manifest.exists()
        else [],
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in s.__dict__.items()},
        "environment": environment(),
        "seconds_finalize": round(time.time() - started, 1),
        "seconds_training": None if trained_s is None else round(trained_s, 1),
    }
    (s.out_dir / f"{s.run_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    (s.out_dir / f"{s.run_name}_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return metrics
