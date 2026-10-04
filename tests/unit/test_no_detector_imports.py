"""The hosted serving container carries no detector libraries (PLAN §0 rule 8; IMPLEMENTATION E5)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "raasta"
HEAVY = {
    "ultralytics",
    "torch",
    "torchvision",
    "onnxruntime",
    "onnx",
    "cv2",
    "rfdetr",
    "tensorflow",
}
BATCH_SIDE = ("models", "training")  # the only packages allowed to import them, and only lazily
SERVING = ("api", "db")  # the hosted container: not even OpenCV
IMAGE_ONLY = {"cv2"}  # pipeline stages may read and write images (lazily), but never run models


def heavy_imports(path: Path) -> list[tuple[int, str, bool]]:
    """``(line, module, at_module_level)`` for each import of a detector library in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top = {id(n) for n in tree.body}
    out = []
    for node in ast.walk(tree):
        names = (
            [a.name for a in node.names] if isinstance(node, ast.Import)
            else [node.module or ""] if isinstance(node, ast.ImportFrom)
            else []
        )  # fmt: skip
        for name in names:
            if name.split(".")[0] in HEAVY:
                out.append((node.lineno, name, id(node) in top))
    return out


def test_serving_code_never_imports_detector_libraries() -> None:
    bad = []
    for f in sorted(SRC.rglob("*.py")):
        rel = f.relative_to(SRC).parts
        if rel[0] in BATCH_SIDE:
            continue
        for line, name, top_level in heavy_imports(f):
            top = name.split(".")[0]
            allowed = top in IMAGE_ONLY and rel[0] not in SERVING and not top_level
            if not allowed:
                bad.append(f"{'/'.join(rel)}:{line} imports {name}")
    assert not bad, "\n".join(bad)


def test_batch_side_packages_import_them_only_inside_functions() -> None:
    bad = []
    for pkg in BATCH_SIDE:
        for f in sorted((SRC / pkg).rglob("*.py")):
            for line, name, top_level in heavy_imports(f):
                if top_level:
                    bad.append(f"{pkg}/{f.name}:{line} imports {name} at module level")
    assert not bad, "\n".join(bad)


def test_scanner_detects_a_violation(tmp_path: Path) -> None:
    f = tmp_path / "x.py"
    f.write_text("import numpy\nimport torch\n\ndef g():\n    from ultralytics import YOLO\n")
    assert [(n, top) for _, n, top in heavy_imports(f)] == [("torch", True), ("ultralytics", False)]
    pytest.importorskip("ast")
