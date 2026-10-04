"""Stage interface and run context (PLAN §5.2, §7; IMPLEMENTATION §2).

A stage declares what it reads and writes; the run manager wires stages into a DAG, caches by
content hash and records a manifest per stage. Stages communicate only through artefacts that are
defined in ``core.contracts`` (plus optional "extra" directories for non-tabular files such as
blurred images).
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from raasta.core.artefacts import read_artefact, write_artefact
from raasta.core.config import Config, Corridor

if TYPE_CHECKING:
    from raasta.core.run import StageRegistry


class StageError(Exception):
    """A stage failed or violated its declared interface."""

    def __init__(self, stage_id: str, message: str) -> None:
        super().__init__(f"{stage_id}: {message}")
        self.stage_id = stage_id


class Stage(ABC):
    """Base class for a pipeline stage. Subclasses set the class variables and implement ``run``."""

    id: ClassVar[str]  # "S08"
    name: ClassVar[str]  # "health"
    inputs: ClassVar[tuple[str, ...]] = ()  # artefact names (contracts) produced by other stages
    outputs: ClassVar[tuple[str, ...]] = ()  # artefact names (contracts) this stage writes
    extra_inputs: ClassVar[tuple[str, ...]] = ()  # extra directories produced by other stages
    extra_outputs: ClassVar[tuple[str, ...]] = ()  # extra directories this stage writes
    config_sections: ClassVar[tuple[str, ...]] = ()  # config sections that affect the output
    version: ClassVar[str] = "1"  # bump to invalidate caches after a logic change
    code_modules: ClassVar[tuple[str, ...]] = ()  # extra modules whose source affects the output

    @property
    def dirname(self) -> str:
        return f"{self.id}_{self.name}"

    def extra_cache_key(self, ctx: RunContext) -> str:
        """Hook for stages that read data outside the DAG (e.g. downloaded files). Default: none."""
        return ""

    @abstractmethod
    def run(self, ctx: RunContext) -> None: ...


@dataclass
class RunContext:
    """What a stage sees while it runs."""

    run_dir: Path
    stage: Stage
    stage_dir: Path
    cfg: Config
    corridor: Corridor
    seed: int
    registry: StageRegistry
    log: logging.Logger = field(default_factory=lambda: logging.getLogger("raasta"))
    warnings: list[str] = field(default_factory=list)
    written: dict[str, int] = field(default_factory=dict)

    # -- artefacts -------------------------------------------------------------------------
    def read(self, name: str) -> pd.DataFrame:
        """Read a declared input artefact (validated against its contract)."""
        if name not in self.stage.inputs:
            raise StageError(self.stage.id, f"read of undeclared input {name!r}")
        producer = self.registry.producer(name)
        return read_artefact(name, self.run_dir / producer.dirname)

    def write(self, name: str, df: pd.DataFrame) -> Path:
        """Validate and write a declared output artefact."""
        if name not in self.stage.outputs:
            raise StageError(self.stage.id, f"write of undeclared output {name!r}")
        path = write_artefact(name, df, self.stage_dir)
        self.written[name] = len(df)
        return path

    def extra_dir(self, name: str) -> Path:
        """Directory of an extra output (writable) or extra input (read from its producer)."""
        if name in self.stage.extra_outputs:
            path = self.stage_dir / name
            path.mkdir(parents=True, exist_ok=True)
            return path
        if name in self.stage.extra_inputs:
            return self.run_dir / self.registry.producer(name).dirname / name
        raise StageError(self.stage.id, f"undeclared extra directory {name!r}")

    # -- helpers ----------------------------------------------------------------------------
    def rng(self, salt: str = "") -> np.random.Generator:
        """A deterministic generator: same seed + stage + salt gives the same stream."""
        digest = hashlib.sha256(f"{self.seed}|{self.stage.id}|{salt}".encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        self.log.warning("%s: %s", self.stage.id, message)
