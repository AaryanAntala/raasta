"""Head-to-head check of a candidate detector against the model it would replace (commercial rebuild plan).

Both models are loaded the way the app serves them (ONNX Runtime) and judged by ``training/evaluate.py`` on the same
splits, so the comparison does not depend on which library trained either model. CPU speed is measured on the CPU
execution provider only (even when a GPU is present), on the same decoded frames, at the app's thresholds.

The candidate passes when, on every evaluation set, each class with ground truth has an AP50 at least the
incumbent's minus ``ap_tolerance``, and its median CPU latency is at most ``max_slowdown`` times the incumbent's
(plan rule: at most 1.5x before speed-ups).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from raasta.training.evaluate import evaluate_detector, read_split, time_detector

CPU = ["CPUExecutionProvider"]


def cpu_session(path: Path, threads: int | None = None) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads or 0  # 0: ONNX Runtime's default (one per physical core)
    return ort.InferenceSession(str(path), sess_options=opts, providers=CPU)


def load_frames(dataset_dir: Path, split: str, n: int) -> list[Any]:
    """``n`` decoded frames of a split, evenly spread over it (the timing input)."""
    import cv2

    truth = read_split(dataset_dir, split)
    if len(truth) < n:
        raise ValueError(
            f"{dataset_dir}/{split} has {len(truth)} images, fewer than the {n} to time"
        )
    step = len(truth) / n
    frames = []
    for i in range(n):
        img = cv2.imread(str(truth[int(i * step)].path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read image {truth[int(i * step)].path}")
        frames.append(img)
    return frames


def verdict(
    incumbent: Mapping[str, Any], candidate: Mapping[str, Any], sets: Sequence[str], ap_tolerance: float, max_slowdown: float
) -> dict[str, Any]:  # fmt: skip
    """Per-class AP50 differences and the speed ratio, with pass or fail."""
    rows, failures = [], []
    for name in sets:
        a, b = incumbent["eval"][name]["per_class"], candidate["eval"][name]["per_class"]
        for c, ma in a.items():
            mb = b.get(c)
            if ma is None:
                continue
            if mb is None:
                raise ValueError(
                    f"{name}: class {c} has ground truth for one model but not the other"
                )
            diff = mb["ap50"] - ma["ap50"]
            rows.append({"set": name, "class": c, "incumbent_ap50": ma["ap50"], "candidate_ap50": mb["ap50"],
                         "diff": diff})  # fmt: skip
            if diff < -ap_tolerance:
                failures.append(f"{name}/{c}: AP50 {mb['ap50']:.3f} against {ma['ap50']:.3f}")
    slowdown = candidate["cpu"]["median_ms"] / incumbent["cpu"]["median_ms"]
    if slowdown > max_slowdown:
        failures.append(f"CPU median {slowdown:.2f}x the incumbent's (limit {max_slowdown}x)")
    return {"passed": not failures, "failures": failures, "ap50": rows, "cpu_slowdown": slowdown,
            "ap_tolerance": ap_tolerance, "max_slowdown": max_slowdown}  # fmt: skip


#: ``(name, function from a detector to its training/evaluate.py metrics)``
Evaluation = tuple[str, Callable[[Any], dict[str, Any]]]


def split_evaluation(
    name: str, root: Path, split: str, operating: Mapping[str, float]
) -> Evaluation:
    """A YOLO-format split, scored by ``evaluate_detector``."""
    return name, lambda det: evaluate_detector(det, root, split, operating)


def run_contest(
    incumbent: Any,
    candidate: Any,
    evaluations: Sequence[Evaluation],
    operating: Mapping[str, float],
    frames: Sequence[Any],
    *,
    ap_tolerance: float = 0.0,
    max_slowdown: float = 1.5,
    tell: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Evaluate and time both detectors. ``incumbent`` and ``candidate`` are detectors on CPU sessions; ``frames``
    are the decoded timing frames (``load_frames``), the first 10 of which warm up; ``operating`` gives the timing
    thresholds."""
    out: dict[str, Any] = {
        "cpu_threads": os.cpu_count(),
        "evaluations": [n for n, _ in evaluations],
    }
    for label, det in (("incumbent", incumbent), ("candidate", candidate)):
        res: dict[str, Any] = {
            "name": det.name,
            "version": det.version,
            "imgsz": int(det.imgsz),
            "eval": {},
        }
        for name, evaluate in evaluations:
            res["eval"][name] = evaluate(det)
            tell(f"{label} {name}: AP50 {res['eval'][name]['overall']['ap50']:.3f}")
        res["cpu"] = time_detector(det, list(frames), operating)
        tell(f"{label} CPU: {res['cpu']['median_ms']:.1f} ms median per frame")
        out[label] = res
    out["verdict"] = verdict(
        out["incumbent"], out["candidate"], [n for n, _ in evaluations], ap_tolerance, max_slowdown
    )
    return out


class ClassView:
    """A detector seen through another class list: its detections of ``classes`` are renumbered to that list, the
    rest are not reported, and thresholds for its other classes are set above 1. Lets a model with more classes
    (Model B: signs, markings, barriers, delineators) be scored on a single-class split, and two models whose class
    lists differ be scored on the same one."""

    def __init__(self, detector: Any, classes: Sequence[str]) -> None:
        missing = [c for c in classes if c not in detector.classes]
        if missing:
            raise ValueError(f"{detector.name} has no classes {missing}")
        self.inner, self.classes = detector, list(classes)
        self.name, self.version, self.imgsz = detector.name, detector.version, detector.imgsz

    def _conf(self, conf: Mapping[str, float]) -> dict[str, float]:
        return {
            c: (float(conf[c]) if c in conf and c in self.classes else 1.01)
            for c in self.inner.classes
        }

    def _view(self, dets: Sequence[Any]) -> list[Any]:
        from dataclasses import replace

        index = {c: i for i, c in enumerate(self.classes)}
        return [replace(d, class_id=index[d.class_name]) for d in dets if d.class_name in index]

    def predict_arrays(
        self, images: Sequence[Any], ids: Sequence[str], conf: Mapping[str, float]
    ) -> list[list[Any]]:
        return [self._view(d) for d in self.inner.predict_arrays(images, ids, self._conf(conf))]
