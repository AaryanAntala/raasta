"""Face and licence-plate boxes from Meta's EgoBlur Gen2 (Apache 2.0; PLAN §8.3, commercial rebuild plan).

EgoBlur Gen2 is two Detectron2 Faster R-CNN detectors, one for faces and one for plates, shipped as TorchScript files.
They need PyTorch and torchvision (whose operators the files call) but not Detectron2. ``EgoBlur`` reproduces the
steps of Meta's Gen2 predictor (``egoblur/predictor.py``, CPU path) for each model:

1. the BGR frame is resized so its short side is ``resize`` px unless that makes the long side longer than ``resize``
   (Detectron2 ``ResizeShortestEdge(1200, 1200)``: a 1920 x 1080 frame becomes 1200 x 675), with Pillow's bilinear
   filter as Detectron2's ``ResizeTransform`` uses, and given to the model as a ``3 x H x W`` uint8 BGR tensor;
2. ``model.inference(..., do_postprocess=False)``; the boxes are scaled back to the frame, clipped to it, and empty
   boxes are dropped (Detectron2 ``detector_postprocess``);
3. only boxes of the model's own class are kept (face 0, plate 1), then torchvision NMS at ``nms_iou`` and a score
   strictly above the threshold.

The scripted models return Detectron2 ``Instances`` objects whose Python class is not available without Detectron2, so
a small TorchScript method (``raasta_detect``) is compiled into each loaded model to return the plain tensors.
Calling an ``EgoBlur`` with a frame gives ``[(kind, score, (x1, y1, x2, y2))]`` with kind ``face`` or ``plate``: the
``privacy`` callable of ``batch_job.process_frames``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ENGINE = "egoblur_gen2"
FACE_CLASS, PLATE_CLASS = 0, 1
_DETECT = """
def raasta_detect(self, image: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    out = self.inference([{"image": image}], None, False)
    inst = out[0]
    boxes = inst._pred_boxes
    scores = inst._scores
    classes = inst._pred_classes
    assert boxes is not None
    assert scores is not None
    assert classes is not None
    return boxes.tensor, scores, classes
"""

Box = tuple[float, float, float, float]


class EgoBlurError(RuntimeError):
    """A blur model cannot be loaded or gives output of an unexpected shape."""


def resized_shape(h: int, w: int, size: int) -> tuple[int, int]:
    """``(H, W)`` of Detectron2's ``ResizeShortestEdge(size, max_size=size)`` for an ``h x w`` frame."""
    scale = size / min(h, w)
    nh, nw = (size, scale * w) if h < w else (scale * h, size)
    if max(nh, nw) > size:
        s = size / max(nh, nw)
        nh, nw = nh * s, nw * s
    return int(nh + 0.5), int(nw + 0.5)


def model_input(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """The ``3 x H x W`` uint8 BGR array the model is given (resized as in step 1)."""
    from PIL import Image

    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
        raise ValueError(f"expected an H x W x 3 uint8 image, got {img_bgr.dtype} {img_bgr.shape}")
    h, w = img_bgr.shape[:2]
    nh, nw = resized_shape(h, w, size)
    out = img_bgr
    if (nh, nw) != (h, w):
        out = np.asarray(
            Image.fromarray(np.ascontiguousarray(img_bgr)).resize(
                (nw, nh), Image.Resampling.BILINEAR
            )
        )
    return np.ascontiguousarray(out.transpose(2, 0, 1))


def postprocess(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    cls: int,
    input_hw: tuple[int, int],
    frame_hw: tuple[int, int],
    nms_iou: float,
    conf: float,
) -> list[tuple[float, Box]]:
    """Steps 2 and 3 on the model's raw ``(N, 4)`` boxes in model-input pixels; ``[(score, box)]``, best first."""
    import torch
    import torchvision

    if boxes.ndim != 2 or boxes.shape[1] != 4 or not (len(boxes) == len(scores) == len(classes)):
        raise EgoBlurError(
            f"unexpected model output: boxes {boxes.shape}, scores {scores.shape}, classes {classes.shape}"
        )
    (ih, iw), (fh, fw) = input_hw, frame_hw
    b = boxes.astype(np.float32) * np.array([fw / iw, fh / ih, fw / iw, fh / ih], dtype=np.float32)
    b[:, 0::2] = b[:, 0::2].clip(0, fw)
    b[:, 1::2] = b[:, 1::2].clip(0, fh)
    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1]) & (classes == cls)
    b, s = b[keep], scores[keep].astype(np.float32)
    if not len(b):
        return []
    order = torchvision.ops.nms(torch.from_numpy(b), torch.from_numpy(s), nms_iou).numpy()
    return [
        (float(s[k]), (float(b[k, 0]), float(b[k, 1]), float(b[k, 2]), float(b[k, 3])))
        for k in order
        if s[k] > conf
    ]


@dataclass(frozen=True)
class _Model:
    kind: str  # face | plate
    cls: int
    conf: float
    module: Any


def load_script(path: Path, device: str = "cpu") -> Any:
    """A Gen2 TorchScript file with ``raasta_detect`` compiled in."""
    import torch
    import torchvision  # noqa: F401  registers the torchvision operators the scripted model calls

    try:
        m = torch.jit.load(str(path), map_location="cpu")  # type: ignore[no-untyped-call]
        m.define(_DETECT)
        return m.to(device)
    except Exception as exc:
        raise EgoBlurError(f"cannot load the EgoBlur model {path}: {exc}") from exc


class EgoBlur:
    """Face and plate detection on one frame at a time; see the module docstring for the exact steps."""

    def __init__(
        self,
        face: Path,
        plate: Path,
        *,
        face_conf: float,
        plate_conf: float,
        nms_iou: float = 0.5,
        resize: int = 1200,
        device: str = "cpu",
        version: str = ENGINE,
    ) -> None:
        self.nms_iou, self.resize, self.device, self.version = nms_iou, resize, device, version
        self._models = [
            _Model("face", FACE_CLASS, face_conf, load_script(face, device)),
            _Model("plate", PLATE_CLASS, plate_conf, load_script(plate, device)),
        ]

    def __call__(self, img_bgr: np.ndarray) -> list[tuple[str, float, Box]]:
        import torch

        x = model_input(img_bgr, self.resize)
        tensor = torch.from_numpy(x).to(self.device)
        out: list[tuple[str, float, Box]] = []
        for m in self._models:
            with torch.no_grad():
                boxes, scores, classes = m.module.raasta_detect(tensor)
            hits = postprocess(
                boxes.cpu().numpy(), scores.cpu().numpy(), classes.cpu().numpy(), m.cls,
                (x.shape[1], x.shape[2]), img_bgr.shape[:2], self.nms_iou, m.conf,
            )  # fmt: skip
            out += [(m.kind, s, b) for s, b in hits]
        return out


def blur_version(cfg: Any) -> str:
    """Engine name plus the first 8 hex digits of each file's sha256."""
    b = cfg.models.blur
    return f"{b.engine}-{b.face.sha256[:8]}-{b.plate.sha256[:8]}"


def blur_files(cfg: Any) -> dict[str, tuple[str, str]]:
    """``{"blur_face" | "blur_plate": (path under data/weights, sha256)}``."""
    b = cfg.models.blur
    return {
        "blur_face": (b.face.weights, b.face.sha256),
        "blur_plate": (b.plate.weights, b.plate.sha256),
    }


def load_egoblur(cfg: Any, weights_dir: Path, device: str | None = None) -> EgoBlur:
    """The configured blur (``models.blur``), with both files checked against their sha256."""
    from raasta.models.registry import ModelError, sha256_of

    b = cfg.models.blur
    paths = []
    for kind, (rel, sha) in blur_files(cfg).items():
        p = Path(rel)
        p = p if p.is_absolute() else weights_dir / p
        if not p.exists():
            raise ModelError(f"EgoBlur model {kind} {p} does not exist")
        if sha256_of(p) != sha:
            raise ModelError(f"EgoBlur model {kind} {p}: sha256 does not match configs/models.yaml")
        paths.append(p)
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    return EgoBlur(paths[0], paths[1], face_conf=b.face.conf, plate_conf=b.plate.conf, nms_iou=b.nms_iou,
                   resize=b.resize, device=device, version=blur_version(cfg))  # fmt: skip
