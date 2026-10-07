"""Where the data and metrics folders are, wherever the program is started from.

``raasta api serve`` started inside ``web/`` (next to the web app) used to create and use ``web/data``, which has no
model weights, and every analysis failed. A relative default now means "the nearest folder of that name, in the
current directory or above it, that holds what the program needs"; an explicit path (argument or environment
variable) is always used as given.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path


def find_dir(name: str, markers: Iterable[str], start: Path | None = None) -> Path:
    """``name`` as a relative path, resolved to the nearest ancestor of ``start`` (default: the working directory)
    where ``name/<marker>`` exists, trying the markers in order; the plain relative path when none does."""
    here = (start or Path.cwd()).resolve()
    for marker in markers:  # the first marker is preferred everywhere before the next one is tried
        for base in (here, *here.parents):
            if (base / name / marker).exists():
                return base / name
    return Path(name)


def data_dir(explicit: Path | None = None) -> Path:
    """The data folder: an argument, else ``RAASTA_DATA_DIR``, else the nearest ``data`` holding weights or runs."""
    if explicit is not None:
        return explicit
    env = os.environ.get("RAASTA_DATA_DIR")
    return Path(env) if env else find_dir("data", ("weights", "runs"))


def metrics_dir() -> Path:
    env = os.environ.get("RAASTA_METRICS_DIR")
    return Path(env) if env else find_dir("metrics", ("model_a_public.json", "field_audit.json"))
