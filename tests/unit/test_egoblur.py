"""EgoBlur Gen2 wrapper: resize, post-processing and config checks (the TorchScript files are only needed by the last
test, which is skipped when they are not in data/weights/egoblur)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from raasta.core.config import load_config
from raasta.models.egoblur import (
    FACE_CLASS,
    PLATE_CLASS,
    EgoBlurError,
    load_egoblur,
    model_input,
    postprocess,
    resized_shape,
)
from raasta.models.registry import ModelError

pytest.importorskip("torchvision")

WEIGHTS = Path(__file__).resolve().parents[2] / "data" / "weights"


@pytest.mark.parametrize(
    ("hw", "expected"),
    [
        ((1080, 1920), (675, 1200)),  # dashcam frame: the long side is capped
        ((1920, 2560), (900, 1200)),
        ((2560, 1920), (1200, 900)),  # portrait
        ((1200, 1200), (1200, 1200)),
        ((600, 800), (900, 1200)),  # small frames are enlarged, as in Meta's predictor
    ],
)
def test_resized_shape_matches_resize_shortest_edge(
    hw: tuple[int, int], expected: tuple[int, int]
) -> None:
    assert resized_shape(*hw, 1200) == expected


def test_model_input_is_pillow_bilinear_bgr_chw() -> None:
    from PIL import Image

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    x = model_input(img, 1200)
    assert x.shape == (3, 675, 1200) and x.dtype == np.uint8
    ref = np.asarray(Image.fromarray(img).resize((1200, 675), Image.Resampling.BILINEAR))
    assert np.array_equal(x, ref.transpose(2, 0, 1))  # channel order is kept (BGR in, BGR out)
    with pytest.raises(ValueError):
        model_input(img.astype(np.float32), 1200)


def test_postprocess_scales_clips_filters_class_nms_and_strict_threshold() -> None:
    boxes = np.array(
        [
            [10, 10, 30, 30],  # face, kept
            [11, 11, 31, 31],  # overlaps the first, lower score: removed by NMS
            [500, 10, 700, 30],  # runs past the right edge: clipped
            [50, 50, 50, 60],  # empty: dropped
            [100, 100, 120, 120],  # other class: dropped
            [200, 200, 220, 220],  # exactly at the threshold: dropped (strictly above is kept)
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7, 0.95, 0.99, 0.5], dtype=np.float32)
    classes = np.array([FACE_CLASS, FACE_CLASS, FACE_CLASS, FACE_CLASS, PLATE_CLASS, FACE_CLASS])
    hits = postprocess(boxes, scores, classes, FACE_CLASS, (675, 600), (1350, 1200), 0.5, 0.5)
    assert [round(s, 2) for s, _ in hits] == [0.9, 0.7]
    assert hits[0][1] == (20.0, 20.0, 60.0, 60.0)  # 2x back to the frame
    assert hits[1][1] == (1000.0, 20.0, 1200.0, 60.0)  # clipped at the frame's width
    assert (
        postprocess(boxes[:0], scores[:0], classes[:0], FACE_CLASS, (1, 1), (1, 1), 0.5, 0.1) == []
    )
    with pytest.raises(EgoBlurError):
        postprocess(boxes[:, :3], scores, classes, FACE_CLASS, (1, 1), (1, 1), 0.5, 0.1)


def test_blur_config_is_typed() -> None:
    b = load_config().models.blur
    assert b.engine == "egoblur_gen2" and b.face.weights.endswith("face_gen2.jit")
    assert b.plate.weights.endswith("lp_gen2.jit") and len(b.face.sha256) == 64


def test_load_refuses_a_wrong_file(tmp_path: Path) -> None:
    cfg = load_config()
    (tmp_path / "egoblur").mkdir()
    for m in (cfg.models.blur.face, cfg.models.blur.plate):
        (tmp_path / m.weights).write_bytes(b"not a model")
    with pytest.raises(ModelError, match="sha256"):
        load_egoblur(cfg, tmp_path, device="cpu")
    with pytest.raises(ModelError, match="does not exist"):
        load_egoblur(cfg, tmp_path / "missing", device="cpu")


@pytest.mark.skipif(
    not (WEIGHTS / "egoblur" / "ego_blur_face_gen2.jit").exists(),
    reason="EgoBlur weights not present",
)
def test_real_models_load_and_find_nothing_on_a_grey_frame() -> None:
    import torch

    torch.set_num_threads(2)
    eb = load_egoblur(load_config(), WEIGHTS, device="cpu")
    blank = np.full((540, 960, 3), 127, dtype=np.uint8)
    assert eb(blank) == []  # a grey frame has no faces or plates
