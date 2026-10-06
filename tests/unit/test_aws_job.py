"""The Vistas instance-mask to YOLO box step of the AWS job (notebooks/aws/job.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")


def _job():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "aws_job", Path(__file__).parents[2] / "notebooks/aws/job.py"
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_instance_mask_becomes_boxes() -> None:
    job = _job()
    inst = np.zeros((100, 200), np.int64)
    inst[10:30, 20:120] = 7 * 256 + 1  # a guard rail (class id 7), instance 1
    inst[50:70, 150:180] = 7 * 256 + 2  # another one
    inst[80:82, 10:12] = 9 * 256  # a catch basin, far too small to keep
    boxes = job.instance_boxes(inst, {7: "crash_barrier", 9: "drain"})
    assert [n for n, _ in boxes] == ["crash_barrier", "crash_barrier"]
    x1, y1, x2, y2 = boxes[0][1]
    assert (x1, y1, x2, y2) == pytest.approx((0.1, 0.1, 0.6, 0.3))
    parts = job.yolo_line("crash_barrier", boxes[0][1]).split()
    assert parts[0] == "0" and [float(v) for v in parts[1:]] == pytest.approx([0.35, 0.2, 0.5, 0.2])
