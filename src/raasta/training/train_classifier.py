"""Train, export and evaluate the sign-type classifier (Classifier C): DINOv2-Small plus a linear layer.

``train_classifier`` reads square sign crops from one or more ImageFolder trees (``<root>/<split>/<sign type>/*.jpg``,
written by ``convert/mapillary_data.py`` and ``convert/synthetic_signs.py``) and trains a linear layer on the class
token and mean patch token of DINOv2-Small (``facebook/dinov2-small``, Apache 2.0), fine-tuning only the backbone's last
``unfreeze_blocks`` blocks at a low learning rate (the rest stays frozen: a few thousand crops cannot retrain it), with
class-balanced sampling and photometric and geometric augmentation (never a horizontal flip: it would turn a left curve
into a right one). The epoch with the best macro F1 on ``val`` is kept. Then it

1. exports backbone and layer to one ONNX file (softmax output, dynamic batch) with the label list in its metadata;
2. checks on the validation crops that ONNX Runtime and PyTorch give the same label and probabilities within
   ``PARITY_MAX_PROB_GAP``, and stops if they do not;
3. scores the ONNX classifier, the way the app runs it, on ``val`` and ``test``: accuracy, macro F1, per-class
   precision, recall and F1, and the confusion matrix.

Outputs in ``out_dir``: ``<run>.onnx``, ``<run>.pth`` (the fine-tuned network), ``<run>_metrics.json`` and ``<run>_manifest.json``.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

BACKBONE = "facebook/dinov2-small"
BACKBONE_LICENCE = "Apache-2.0"
PARITY_MAX_PROB_GAP = 1e-3
SUFFIXES = (".jpg", ".jpeg", ".png")


class ClassifierParityError(RuntimeError):
    """The ONNX export does not reproduce the PyTorch classifier."""


@dataclass
class ClassifierSettings:
    roots: list[Path]  # ImageFolder trees with train/val/test
    out_dir: Path
    run_name: str
    labels: list[str]  # the taxonomy's sign types; crops of other folders are refused
    imgsz: int = 224
    epochs: int = 30
    batch: int = 64
    lr: float = 1e-3
    #: the last DINOv2 blocks (and the final norm) fine-tuned at ``lr_backbone``; 0 keeps the backbone frozen
    unfreeze_blocks: int = 4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    seed: int = 0
    workers: int = 2
    extra: dict[str, Any] = field(default_factory=dict)


def list_crops(roots: Sequence[Path], split: str, labels: Sequence[str]) -> list[tuple[Path, int]]:
    """``(path, label index)`` of every crop of ``split`` under the roots; an unknown label folder is an error."""
    index = {c: i for i, c in enumerate(labels)}
    out: list[tuple[Path, int]] = []
    for root in roots:
        d = root / split
        if not d.is_dir():
            continue
        for cls_dir in sorted(p for p in d.iterdir() if p.is_dir()):
            if cls_dir.name not in index:
                raise ValueError(
                    f"{cls_dir}: {cls_dir.name!r} is not one of the labels {list(labels)}"
                )
            out += [
                (p, index[cls_dir.name])
                for p in sorted(cls_dir.iterdir())
                if p.suffix.lower() in SUFFIXES
            ]
    return out


def build_net(n_labels: int) -> Any:
    import torch
    from torch import nn
    from transformers import AutoModel

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = AutoModel.from_pretrained(BACKBONE)
            self.backbone.requires_grad_(False)
            width = int(self.backbone.config.hidden_size)
            self.head = nn.Linear(2 * width, n_labels)

        def features(self, x: torch.Tensor) -> torch.Tensor:
            tokens = self.backbone(pixel_values=x).last_hidden_state
            return torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.softmax(self.head(self.features(x)), dim=1)

    return Net()


class EvalTransform:
    """The app's pre-processing of a crop (``dinov2_classifier.preprocess``) on a PIL image."""

    def __init__(self, imgsz: int) -> None:
        self.imgsz = imgsz

    def __call__(self, img: Any) -> Any:
        import torch

        from raasta.models.dinov2_classifier import preprocess

        bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
        return torch.from_numpy(preprocess([bgr], self.imgsz)[0])


class Crops:
    """``(image tensor, label index)`` per crop. Defined at module level so data-loader worker processes (spawned on
    Windows) can rebuild it."""

    def __init__(self, items: list[tuple[Path, int]], tf: Callable[[Any], Any]) -> None:
        self.items, self.tf = items, tf

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[Any, int]:
        from PIL import Image

        path, y = self.items[i]
        with Image.open(path) as im:
            return self.tf(im.convert("RGB")), y


def _datasets(s: ClassifierSettings) -> dict[str, Crops]:
    import torch
    from torchvision.transforms import v2

    from raasta.models.dinov2_classifier import IMAGENET_MEAN, IMAGENET_STD

    norm = v2.Normalize(IMAGENET_MEAN.tolist(), IMAGENET_STD.tolist())
    train_tf = v2.Compose([
        v2.PILToTensor(),
        v2.RandomResizedCrop(s.imgsz, scale=(0.75, 1.0), ratio=(0.85, 1.18), antialias=True),
        v2.RandomApply([v2.RandomRotation(10)], p=0.5),
        v2.RandomApply([v2.RandomPerspective(0.2, p=1.0)], p=0.3),
        v2.ColorJitter(0.35, 0.35, 0.3, 0.03),
        v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.8))], p=0.3),
        v2.ToDtype(torch.float32, scale=True),
        norm,
    ])  # fmt: skip
    return {
        split: Crops(
            list_crops(s.roots, split, s.labels),
            train_tf if split == "train" else EvalTransform(s.imgsz),
        )
        for split in ("train", "val", "test")
    }


def scores(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> dict[str, Any]:
    """Accuracy, macro F1 over labels with test examples, per-class precision/recall/F1 and the confusion matrix."""
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[int(t), int(p)] += 1
    per: dict[str, Any] = {}
    f1s = []
    for k, c in enumerate(labels):
        support = int(cm[k].sum())
        if support == 0:
            per[c] = None
            continue
        tp = int(cm[k, k])
        prec = tp / int(cm[:, k].sum()) if cm[:, k].sum() else 0.0
        rec = tp / support
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"support": support, "precision": prec, "recall": rec, "f1": f1}
        f1s.append(f1)
    return {
        "n": len(y_true),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else None,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "per_class": per,
        "confusion": {"labels": list(labels), "matrix": cm.tolist()},
    }


def export_onnx(net: Any, labels: Sequence[str], imgsz: int, dst: Path) -> Path:
    import onnx
    import torch

    from raasta.models.dinov2_classifier import Dinov2Meta

    net = net.to("cpu").float().eval()
    x = torch.zeros(1, 3, imgsz, imgsz)
    tmp = dst.with_suffix(".tmp.onnx")
    torch.onnx.export(net, (x,), str(tmp), opset_version=17, input_names=["images"], output_names=["probs"],
                      dynamic_axes={"images": {0: "n"}, "probs": {0: "n"}}, dynamo=False)  # fmt: skip
    m = onnx.load(str(tmp))
    del m.metadata_props[:]
    for k, v in Dinov2Meta(list(labels), imgsz).to_props().items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(dst))
    tmp.unlink()
    return dst


def check_parity(
    net: Any, onnx_path: Path, crops: Sequence[np.ndarray], labels: Sequence[str]
) -> dict[str, Any]:
    import onnxruntime as ort
    import torch

    from raasta.models.dinov2_classifier import Dinov2OnnxClassifier, preprocess

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    clf = Dinov2OnnxClassifier("parity", onnx_path, list(labels), "parity", session=session)
    net = net.to("cpu").float().eval()
    with torch.no_grad():
        ref = net(torch.from_numpy(preprocess(crops, clf.imgsz))).numpy()
    ours = clf.probabilities(crops)
    gap = float(np.abs(ref - ours).max()) if len(crops) else 0.0
    same = bool((ref.argmax(1) == ours.argmax(1)).all())
    if gap > PARITY_MAX_PROB_GAP or not same:
        raise ClassifierParityError(
            f"ONNX and PyTorch differ: max probability gap {gap:.2e}, same labels {same}"
        )
    return {"crops": len(crops), "max_prob_gap": gap}


def evaluate(clf: Any, items: Sequence[tuple[Path, int]], labels: Sequence[str]) -> dict[str, Any]:
    import cv2

    crops = []
    for p, _ in items:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read crop {p}")
        crops.append(img)
    index = {c: i for i, c in enumerate(labels)}
    pred = np.array([index[lab] for lab, _ in clf.predict(crops)], dtype=np.int64)
    return scores(np.array([y for _, y in items], dtype=np.int64), pred, labels)


def train_classifier(s: ClassifierSettings, tell: Callable[[str], None] = print) -> dict[str, Any]:
    import cv2
    import torch

    from raasta.models.dinov2_classifier import Dinov2OnnxClassifier
    from raasta.training.train_rfdetr import environment

    torch.manual_seed(s.seed)
    data = _datasets(s)
    counts = {sp: dict(Counter(s.labels[y] for _, y in data[sp].items)) for sp in data}
    tell(f"crops: {counts}")
    if not data["train"].items or not data["val"].items:
        raise ValueError("no train or val crops found")
    present = sorted({y for _, y in data["train"].items})
    missing = [s.labels[k] for k in range(len(s.labels)) if k not in present]
    freq = Counter(y for _, y in data["train"].items)
    weights = [1.0 / freq[y] for _, y in data["train"].items]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights, num_samples=len(weights), replacement=True
    )
    loader = torch.utils.data.DataLoader(data["train"], batch_size=s.batch, sampler=sampler,
                                         num_workers=s.workers, persistent_workers=s.workers > 0)  # fmt: skip
    val_loader = torch.utils.data.DataLoader(data["val"], batch_size=s.batch, num_workers=s.workers)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_net(len(s.labels)).to(device)
    tuned: list[Any] = []
    if s.unfreeze_blocks:
        blocks = list(net.backbone.encoder.layer)[-s.unfreeze_blocks :]
        for m in [*blocks, net.backbone.layernorm]:
            m.requires_grad_(True)
            tuned += list(m.parameters())
    groups = [{"params": list(net.head.parameters()), "lr": s.lr}]
    if tuned:
        groups.append({"params": tuned, "lr": s.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=s.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s.epochs * max(1, len(loader)))
    best: tuple[float, int, dict[str, Any]] = (-1.0, -1, {})
    s.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    history = []
    for epoch in range(s.epochs):
        net.train()
        net.backbone.eval()  # no dropout in the backbone; its tuned blocks still learn
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            amp = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device == "cuda"
                else contextlib.nullcontext()
            )
            grad = contextlib.nullcontext() if tuned else torch.no_grad()
            with grad, amp:  # bf16 on the GPU; the frozen part needs no gradients
                f = net.features(x)
            loss = torch.nn.functional.cross_entropy(net.head(f.float()), y)
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(y)
        net.eval()
        preds, ys = [], []
        with torch.no_grad():
            for x, y in val_loader:
                preds.append(net(x.to(device)).argmax(1).cpu().numpy())
                ys.append(y.numpy())
        val = scores(np.concatenate(ys), np.concatenate(preds), s.labels)
        history.append({"epoch": epoch, "loss": total / len(data["train"]), "val_macro_f1": val["macro_f1"],
                        "val_accuracy": val["accuracy"]})  # fmt: skip
        tell(
            f"epoch {epoch}: loss {history[-1]['loss']:.4f} val macro F1 {val['macro_f1']:.3f} acc {val['accuracy']:.3f}"
        )
        if (val["macro_f1"] or 0.0) > best[0]:
            best = (
                val["macro_f1"] or 0.0,
                epoch,
                {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            )
    net.load_state_dict(best[2])
    head_path = (
        s.out_dir / f"{s.run_name}.pth"
    )  # the whole fine-tuned network (backbone blocks + layer)
    torch.save(best[2], head_path)
    onnx_path = export_onnx(net, s.labels, s.imgsz, s.out_dir / f"{s.run_name}.onnx")
    val_crops: list[np.ndarray] = []
    for p, _ in data["val"].items[:256]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read crop {p}")
        val_crops.append(img)
    parity = check_parity(net, onnx_path, val_crops, s.labels)
    tell(f"parity: {parity}")
    import onnxruntime as ort

    from raasta.models.onnx_backend import providers

    clf = Dinov2OnnxClassifier("C", onnx_path, s.labels, "eval",
                               session=ort.InferenceSession(str(onnx_path), providers=providers()))  # fmt: skip
    metrics: dict[str, Any] = {
        "run": s.run_name,
        "best_epoch": best[1],
        "val": evaluate(clf, data["val"].items, s.labels),
        "test": evaluate(clf, data["test"].items, s.labels),
        "labels_without_training_crops": missing,
        "history": history,
    }
    tell(f"test: accuracy {metrics['test']['accuracy']} macro F1 {metrics['test']['macro_f1']}")
    from raasta.training.convert.common import sha256_file

    manifest = {
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(s).items()},
        "roots": [str(r) for r in s.roots],
        "backbone": BACKBONE,
        "backbone_licence": BACKBONE_LICENCE,
        "crops": counts,
        "onnx_sha256": sha256_file(onnx_path),
        "weights_sha256": sha256_file(head_path),
        "parity": parity,
        "minutes_training": round((time.time() - t0) / 60, 1),
        "environment": environment(),
    }
    (s.out_dir / f"{s.run_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (s.out_dir / f"{s.run_name}_manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                                           encoding="utf-8")  # fmt: skip
    return metrics
