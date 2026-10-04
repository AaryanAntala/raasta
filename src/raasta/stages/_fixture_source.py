"""Shared helpers for stages that run in fixture mode (corridor ``imagery: fixture``)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from raasta.core.stage import RunContext, StageError
from raasta.fixture import default_fixture_dir


def is_fixture(ctx: RunContext) -> bool:
    return ctx.corridor.imagery == "fixture"


def fixture_dir() -> Path:
    return default_fixture_dir()


def fixture_cache_key(names: tuple[str, ...]) -> str:
    """Hash of the fixture files a stage reads, so editing the fixture invalidates the cache."""
    h = hashlib.sha256()
    for n in names:
        f = fixture_dir() / n
        h.update(n.encode())
        h.update(f.read_bytes() if f.exists() else b"missing")
    return h.hexdigest()


def require_fixture(ctx: RunContext, task: str) -> None:
    if not is_fixture(ctx):
        raise StageError(
            ctx.stage.id,
            f"real imagery ({ctx.corridor.imagery}) is not implemented yet (task {task}); "
            "use a corridor with imagery: fixture",
        )
