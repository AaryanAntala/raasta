"""Where stages S02 and S03 find the GPU job's output for a real corridor (``raasta gpu import``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from raasta.core.stage import RunContext, StageError


def gpu_dir(ctx: RunContext) -> Path:
    return ctx.run_dir.parent.parent / "gpu" / ctx.corridor.id


def gpu_file(ctx: RunContext, name: str) -> Path:
    path = gpu_dir(ctx) / name
    if not path.exists():
        raise StageError(
            ctx.stage.id,
            f"{path} is missing: build the bundle (raasta gpu bundle), run the GPU job and import it (raasta gpu import)",
        )
    return path


def gpu_manifest(ctx: RunContext) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(gpu_file(ctx, "job_manifest.json").read_text())
    if manifest["bundle"]["run"] != ctx.run_dir.name:
        raise StageError(
            ctx.stage.id, f"the imported GPU result belongs to run {manifest['bundle']['run']}"
        )
    return manifest


def gpu_cache_key(ctx: RunContext, names: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for n in names:
        p = gpu_dir(ctx) / n
        h.update(p.read_bytes() if p.exists() else b"missing")
    return h.hexdigest()
