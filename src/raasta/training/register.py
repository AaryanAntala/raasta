"""Put a trained model into ``configs/models.yaml`` (commercial rebuild plan).

``register`` reads a training run's outputs (``<run>.pth``, ``<run>.onnx``, ``<run>_metrics.json``) and writes, in the
role's block of models.yaml, the native weights and the ONNX export with their sha256 and the score thresholds:

- detectors: each class's threshold is the score with the best F1 on the model's own validation split
  (``training/evaluate.py``); ``default_conf`` is the lowest of them, for classes the model was not trained on;
- the sign-type classifier has no threshold (``default_conf`` stays 0).

Thresholds never come from the held-out corridors. The block is edited line by line, so the comments in models.yaml
stay as they are; every field written must already be present in the block (``weights``, ``sha256``,
``onnx_weights``, ``onnx_sha256`` and, for detectors, ``default_conf`` and ``class_conf``). The result is loaded
with ``load_config`` before it is saved, so a broken file is never written.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from raasta.training.convert.common import sha256_file

SECTIONS = {"registry", "supplements"}


def thresholds_from_metrics(metrics: dict[str, Any], classes: list[str]) -> dict[str, float]:
    """Best-F1 score threshold of each class on the validation split, rounded to 3 decimals."""
    per = metrics["val"]["per_class"]
    out = {}
    for c in classes:
        m = per.get(c)
        if m is None:
            continue
        out[c] = round(float(m["best_f1"]["threshold"]), 3)
    if not out:
        raise ValueError("no class has validation ground truth: no threshold can be set")
    return out


def _block(lines: list[str], section: str, role: str) -> tuple[int, int]:
    """Line range ``[start, end)`` of ``role`` inside the top-level ``section`` of models.yaml."""
    try:
        top = next(i for i, ln in enumerate(lines) if ln.rstrip() == f"{section}:")
    except StopIteration:
        raise ValueError(f"models.yaml has no {section} section") from None
    start = None
    for i in range(top + 1, len(lines)):
        ln = lines[i]
        if ln and not ln.startswith(" ") and not ln.startswith("#"):
            break  # next top-level section
        if re.match(rf"^  {re.escape(role)}:(\s|$)", ln):
            start = i
            continue
        if start is not None and re.match(r"^  \S", ln) and not ln.lstrip().startswith("#"):
            return start, i
    if start is None:
        raise ValueError(f"models.yaml has no {section}.{role} block")
    end = start + 1
    while end < len(lines) and (lines[end].startswith("    ") or not lines[end].strip()):
        end += 1
    return start, end


def _set(lines: list[str], start: int, end: int, key: str, value: str) -> None:
    for i in range(start + 1, end):
        m = re.match(rf"^(    {re.escape(key)}:)\s*[^#]*?(\s*#.*)?$", lines[i])
        if m:
            lines[i] = f"{m.group(1)} {value}{m.group(2) or ''}"
            return
    raise ValueError(f"the block at line {start + 1} has no {key} field to set")


def register(
    config_dir: Path,
    weights_dir: Path,
    role: str,
    out_dir: Path,
    run: str,
    *,
    detector: bool = True,
) -> dict[str, Any]:
    """Write the run's files and thresholds into the role's block; returns what was written. Two registrations
    never interleave (a lock file next to models.yaml)."""
    import os
    import time

    lock = config_dir / "models.yaml.lock"
    for _ in range(600):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(0.5)
    else:
        raise TimeoutError(f"{lock} is held by another registration")
    try:
        return _register(config_dir, weights_dir, role, out_dir, run, detector=detector)
    finally:
        os.close(fd)
        lock.unlink()


def _register(
    config_dir: Path, weights_dir: Path, role: str, out_dir: Path, run: str, *, detector: bool
) -> dict[str, Any]:
    from raasta.core.config import load_config

    onnx = out_dir / f"{run}.onnx"
    native = next(
        (p for p in (out_dir / f"{run}.pth", out_dir / f"{run}_head.pt") if p.exists()), None
    )
    if not onnx.exists() or native is None:
        raise FileNotFoundError(f"{out_dir} has no {run}.onnx with its native weights")

    def rel(p: Path) -> str:
        return p.resolve().relative_to(weights_dir.resolve()).as_posix()

    path = config_dir / "models.yaml"
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    cfg = load_config(config_dir)
    section = "supplements" if role in cfg.models.supplements else "registry"
    start, end = _block(lines, section, role)
    written: dict[str, Any] = {
        "weights": rel(native), "sha256": sha256_file(native), "onnx_weights": rel(onnx), "onnx_sha256": sha256_file(onnx),
    }  # fmt: skip
    for k, v in written.items():
        _set(lines, start, end, k, v)
    if detector:
        from raasta.models.registry import expected_classes

        metrics = json.loads((out_dir / f"{run}_metrics.json").read_text(encoding="utf-8"))
        thr = thresholds_from_metrics(metrics, expected_classes(role, cfg))
        _set(lines, start, end, "default_conf", f"{min(thr.values()):.3f}")
        _set(
            lines,
            start,
            end,
            "class_conf",
            "{" + ", ".join(f"{c}: {t:.3f}" for c, t in thr.items()) + "}",
        )
        written["thresholds"] = thr
    new = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    tmp = config_dir / "models.yaml.new"
    tmp.write_text(new, encoding="utf-8")
    try:
        check_dir = config_dir  # load_config reads models.yaml by name: swap only after it parses
        path.replace(config_dir / "models.yaml.bak")
        tmp.replace(path)
        load_config(check_dir)
    except Exception:
        (config_dir / "models.yaml.bak").replace(path)
        raise
    (config_dir / "models.yaml.bak").unlink()
    return written
