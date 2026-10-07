"""Run manager: stage registry, DAG ordering, content-hash caching and manifests.

PLAN §5.2 (artefacts are the source of truth; content-hash caching), §7 (orchestration).

Layout of a run::

    data/runs/<run_id>/
        _run.json                  run metadata (corridor, config hashes, git)
        _last_execution.json       what the last ``execute`` did (ran / cached / skipped)
        S08_health/
            segment_distress.parquet
            _manifest.json         stage id, cache key, input and output hashes, timings, warnings
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from raasta.core.artefacts import artefact_path
from raasta.core.config import SECTION_NAMES, Config
from raasta.core.contracts import ContractError, get_contract
from raasta.core.stage import RunContext, Stage, StageError

log = logging.getLogger("raasta.run")

MANIFEST = "_manifest.json"
RUN_META = "_run.json"
FINAL_STAGE_DIR = "S15_plans"  # a run is finished when this stage has written its manifest
LAST_EXECUTION = "_last_execution.json"
_STAGE_ID = re.compile(r"^S\d{2}$")


class RunError(Exception):
    """Problems with the run itself (unknown stage, missing upstream, bad registry)."""


# --------------------------------------------------------------------------------------------
# hashing and environment helpers
# --------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(directory: Path) -> tuple[str, int, int]:
    """Combined hash, file count and total bytes of a directory tree (sorted, content-based)."""
    h = hashlib.sha256()
    n = total = 0
    for f in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = f.relative_to(directory).as_posix()
        h.update(rel.encode())
        h.update(sha256_file(f).encode())
        n += 1
        total += f.stat().st_size
    return h.hexdigest(), n, total


def git_info(repo_root: Path | None = None) -> dict[str, Any]:
    """Short commit sha and dirty flag, or ``nogit`` when unavailable (never raises)."""
    cwd = repo_root or Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout.strip()
        )
        return {"sha": sha, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"sha": "nogit", "dirty": False}


def _module_file(module: str) -> Path | None:
    spec = importlib.util.find_spec(module)
    return Path(spec.origin) if spec and spec.origin else None


@functools.cache
def _file_hash_cached(path: str, mtime_ns: int) -> str:
    return sha256_file(Path(path))


def _source_hash(path: Path) -> str:
    return _file_hash_cached(str(path), path.stat().st_mtime_ns)


def code_version(stage: Stage) -> str:
    """Hash of the sources that determine a stage's behaviour.

    Includes the stage's own module, any modules it declares in ``code_modules`` and the shared
    ``raasta.core`` package, so editing shared code invalidates caches instead of silently reusing
    stale results.
    """
    files: set[Path] = set()
    mod = importlib.import_module(type(stage).__module__)
    if getattr(mod, "__file__", None):
        files.add(Path(mod.__file__))  # type: ignore[arg-type]
    for name in stage.code_modules:
        f = _module_file(name)
        if f is not None:
            files.add(f)
    core_dir = Path(__file__).resolve().parent
    files.update(core_dir.glob("*.py"))
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.name.encode())
        h.update(_source_hash(f).encode())
    return h.hexdigest()[:16]


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------
class StageRegistry:
    """Validated set of stages with a deterministic topological order."""

    def __init__(self, stages: Iterable[Stage]) -> None:
        self._stages: dict[str, Stage] = {}
        self._producers: dict[str, Stage] = {}
        for st in stages:
            self._add(st)
        self._deps = self._resolve_dependencies()
        self._order = self._toposort()

    def _add(self, st: Stage) -> None:
        if not _STAGE_ID.match(st.id):
            raise RunError(f"stage id {st.id!r} must look like 'S08'")
        if st.id in self._stages:
            raise RunError(f"duplicate stage id {st.id}")
        for sec in st.config_sections:
            if sec not in SECTION_NAMES:
                raise RunError(f"{st.id}: unknown config section {sec!r}")
        for art in st.outputs:
            try:
                get_contract(art)
            except ContractError as exc:
                raise RunError(f"{st.id}: output {art!r} has no contract") from exc
        for name in (*st.outputs, *st.extra_outputs):
            if name in self._producers:
                raise RunError(
                    f"{name!r} is produced by both {self._producers[name].id} and {st.id}"
                )
            self._producers[name] = st
        self._stages[st.id] = st

    def _resolve_dependencies(self) -> dict[str, set[str]]:
        deps: dict[str, set[str]] = {}
        for st in self._stages.values():
            d: set[str] = set()
            for name in (*st.inputs, *st.extra_inputs):
                producer = self._producers.get(name)
                if producer is None:
                    raise RunError(f"{st.id}: input {name!r} is produced by no stage")
                if producer.id == st.id:
                    raise RunError(f"{st.id}: reads its own output {name!r}")
                d.add(producer.id)
            deps[st.id] = d
        return deps

    def _toposort(self) -> list[str]:
        remaining = {sid: set(d) for sid, d in self._deps.items()}
        order: list[str] = []
        while remaining:
            ready = sorted(sid for sid, d in remaining.items() if not d)
            if not ready:
                raise RunError(f"dependency cycle among stages {sorted(remaining)}")
            order.extend(ready)
            for sid in ready:
                del remaining[sid]
            for d in remaining.values():
                d.difference_update(ready)
        return order

    # -- queries ----------------------------------------------------------------------------
    def __iter__(self) -> Iterator[Stage]:
        return (self._stages[sid] for sid in self._order)

    def __len__(self) -> int:
        return len(self._stages)

    def ids(self) -> list[str]:
        return list(self._order)

    def get(self, stage_id: str) -> Stage:
        try:
            return self._stages[stage_id]
        except KeyError as exc:
            raise RunError(f"unknown stage {stage_id!r} (known: {self.ids()})") from exc

    def producer(self, name: str) -> Stage:
        try:
            return self._producers[name]
        except KeyError as exc:
            raise RunError(f"no stage produces {name!r}") from exc

    def upstream(self, stage_id: str) -> set[str]:
        """All stages ``stage_id`` depends on, transitively."""
        seen: set[str] = set()
        stack = list(self._deps[self.get(stage_id).id])
        while stack:
            sid = stack.pop()
            if sid not in seen:
                seen.add(sid)
                stack.extend(self._deps[sid])
        return seen

    def downstream(self, stage_id: str) -> set[str]:
        """All stages that depend on ``stage_id``, transitively."""
        self.get(stage_id)
        children: dict[str, set[str]] = defaultdict(set)
        for sid, deps in self._deps.items():
            for d in deps:
                children[d].add(sid)
        seen: set[str] = set()
        stack = list(children[stage_id])
        while stack:
            sid = stack.pop()
            if sid not in seen:
                seen.add(sid)
                stack.extend(children[sid])
        return seen


# --------------------------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------------------------
Action = Literal["ran", "cached", "skipped"]


@dataclass(frozen=True)
class StageAction:
    stage_id: str
    action: Action
    seconds: float = 0.0
    reason: str = ""


@dataclass
class ExecutionReport:
    run_id: str
    actions: dict[str, StageAction] = field(default_factory=dict)

    def with_action(self, action: Action) -> list[str]:
        return [sid for sid, a in self.actions.items() if a.action == action]

    @property
    def ran(self) -> list[str]:
        return self.with_action("ran")

    @property
    def cached(self) -> list[str]:
        return self.with_action("cached")

    @property
    def skipped(self) -> list[str]:
        return self.with_action("skipped")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunManager:
    """Creates or reopens a run directory and executes stages with caching."""

    def __init__(
        self,
        data_dir: Path,
        registry: StageRegistry,
        cfg: Config,
        corridor_id: str,
        run_id: str | None = None,
    ) -> None:
        if corridor_id not in cfg.corridors:
            raise RunError(f"unknown corridor {corridor_id!r} (known: {sorted(cfg.corridors)})")
        self.registry = registry
        self.cfg = cfg
        self.corridor = cfg.corridors[corridor_id]
        self.runs_dir = data_dir / "runs"
        self.run_id = run_id or self._new_run_id()
        self.run_dir = self.runs_dir / self.run_id
        existing = (self.run_dir / RUN_META).exists()
        if run_id is not None and not existing:
            raise RunError(f"run {run_id!r} not found under {self.runs_dir}")
        if existing:
            meta = json.loads((self.run_dir / RUN_META).read_text(encoding="utf-8"))
            if meta["corridor_id"] != corridor_id:
                raise RunError(
                    f"run {self.run_id} belongs to corridor {meta['corridor_id']!r}, not {corridor_id!r}"
                )
            created = meta["created_at"]
        else:
            created = _now()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            self.run_dir / RUN_META,
            {
                "run_id": self.run_id,
                "corridor_id": corridor_id,
                "created_at": created,
                "updated_at": _now(),
                "git": git_info(),
                "seed": cfg.pipeline.seed,
                "config_hashes": cfg.section_hashes(),
            },
        )

    # -- run ids ----------------------------------------------------------------------------
    def _new_run_id(self) -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        digest = hashlib.sha256(
            _canonical([self.corridor.id, self.cfg.section_hashes()]).encode()
        ).hexdigest()[:8]
        return f"{stamp}-{digest}"

    @staticmethod
    def latest_run(
        data_dir: Path, corridor_id: str | None = None, *, finished: bool = False
    ) -> str | None:
        """Most recently created run id (optionally for one corridor), or ``None``. ``finished``: only runs whose
        last stage (the works plans) has written its manifest; a run still being made, or one that stopped early,
        is not served."""
        best: tuple[str, str] | None = None
        for meta_file in (data_dir / "runs").glob(f"*/{RUN_META}"):
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if corridor_id and meta["corridor_id"] != corridor_id:
                continue
            if finished and not (meta_file.parent / FINAL_STAGE_DIR / MANIFEST).exists():
                continue
            key = (meta["created_at"], meta["run_id"])
            if best is None or key > best:
                best = key
        return best[1] if best else None

    # -- manifests --------------------------------------------------------------------------
    def stage_dir(self, stage: Stage) -> Path:
        return self.run_dir / stage.dirname

    def manifest(self, stage_id: str) -> dict[str, Any] | None:
        f = self.stage_dir(self.registry.get(stage_id)) / MANIFEST
        if not f.exists():
            return None
        data: dict[str, Any] = json.loads(f.read_text(encoding="utf-8"))
        return data

    def _make_ctx(self, stage: Stage) -> RunContext:
        return RunContext(
            run_dir=self.run_dir,
            stage=stage,
            stage_dir=self.stage_dir(stage),
            cfg=self.cfg,
            corridor=self.corridor,
            seed=self.cfg.pipeline.seed,
            registry=self.registry,
            log=logging.getLogger(f"raasta.stage.{stage.id}"),
        )

    def cache_key(self, stage: Stage) -> str:
        inputs: dict[str, str] = {}
        for name in (*stage.inputs, *stage.extra_inputs):
            producer = self.registry.producer(name)
            man = self.manifest(producer.id)
            if man is None:
                raise RunError(
                    f"{stage.id} needs {name!r} from {producer.id}, which has not run in "
                    f"{self.run_id}"
                )
            inputs[name] = man["outputs"][name]["sha256"]
        parts = {
            "stage": stage.id,
            "version": stage.version,
            "code": code_version(stage),
            "config": {sec: self.cfg.section_hash(sec) for sec in stage.config_sections},
            "corridor": hashlib.sha256(
                _canonical(self.corridor.model_dump(mode="json")).encode()
            ).hexdigest(),
            "seed": self.cfg.pipeline.seed,
            "inputs": inputs,
            "extra": stage.extra_cache_key(self._make_ctx(stage)),
        }
        return hashlib.sha256(_canonical(parts).encode()).hexdigest()

    def _is_cached(self, stage: Stage, key: str) -> bool:
        man = self.manifest(stage.id)
        if man is None or man.get("status") != "ok" or man.get("cache_key") != key:
            return False
        sdir = self.stage_dir(stage)
        for name in stage.outputs:
            info = man["outputs"].get(name)
            path = artefact_path(name, sdir)
            if info is None or not path.exists() or sha256_file(path) != info["sha256"]:
                return False
        for name in stage.extra_outputs:
            info = man["outputs"].get(name)
            d = sdir / name
            if info is None or not d.is_dir():
                return False
            files = [p for p in d.rglob("*") if p.is_file()]
            if len(files) != info["files"] or sum(p.stat().st_size for p in files) != info["bytes"]:
                return False
        return True

    # -- running a stage -------------------------------------------------------------------
    def _run_stage(self, stage: Stage, key: str) -> float:
        sdir = self.stage_dir(stage)
        if sdir.exists():
            shutil.rmtree(sdir)
        sdir.mkdir(parents=True)
        ctx = self._make_ctx(stage)
        started = _now()
        t0 = time.perf_counter()
        try:
            stage.run(ctx)
            missing = [n for n in stage.outputs if n not in ctx.written]
            if missing:
                raise StageError(stage.id, f"declared outputs not written: {missing}")
            for name in stage.extra_outputs:
                (sdir / name).mkdir(exist_ok=True)
        except StageError:
            shutil.rmtree(sdir, ignore_errors=True)
            raise
        except BaseException as exc:
            shutil.rmtree(sdir, ignore_errors=True)
            if isinstance(exc, Exception):
                raise StageError(stage.id, f"{type(exc).__name__}: {exc}") from exc
            raise
        seconds = time.perf_counter() - t0

        outputs: dict[str, dict[str, Any]] = {}
        for name in stage.outputs:
            path = artefact_path(name, sdir)
            outputs[name] = {
                "kind": "artefact",
                "file": path.name,
                "sha256": sha256_file(path),
                "rows": ctx.written[name],
            }
        for name in stage.extra_outputs:
            digest, n, total = hash_tree(sdir / name)
            outputs[name] = {"kind": "extra", "sha256": digest, "files": n, "bytes": total}

        _atomic_write_json(
            sdir / MANIFEST,
            {
                "stage_id": stage.id,
                "name": stage.name,
                "status": "ok",
                "version": stage.version,
                "code_version": code_version(stage),
                "git": git_info(),
                "cache_key": key,
                "config_sections": {s: self.cfg.section_hash(s) for s in stage.config_sections},
                "inputs": {
                    n: self.manifest(self.registry.producer(n).id)["outputs"][n]["sha256"]  # type: ignore[index]
                    for n in (*stage.inputs, *stage.extra_inputs)
                },
                "outputs": outputs,
                "seconds": round(seconds, 4),
                "started_at": started,
                "finished_at": _now(),
                "warnings": ctx.warnings,
            },
        )
        return seconds

    # -- execute ----------------------------------------------------------------------------
    def execute(
        self,
        *,
        from_stage: str | None = None,
        until_stage: str | None = None,
        force: Iterable[str] = (),
    ) -> ExecutionReport:
        """Run the DAG.

        ``from_stage``: that stage and everything downstream of it are eligible; upstream stages
        are assumed to have run already (they must have manifests). ``until_stage``: that stage and
        everything upstream of it are eligible. ``force``: stage ids to re-run even if cached (use
        ``"all"`` for every eligible stage). Downstream stages re-run only if their inputs'
        content actually changed.
        """
        reg = self.registry
        eligible = set(reg.ids())
        if from_stage:
            eligible &= {from_stage} | reg.downstream(from_stage)
        if until_stage:
            eligible &= {until_stage} | reg.upstream(until_stage)
        forced = set(force)
        if "all" in forced:
            forced = set(reg.ids())
        for sid in forced:
            reg.get(sid)

        report = ExecutionReport(self.run_id)
        started = _now()
        for stage in reg:
            if stage.id not in eligible:
                report.actions[stage.id] = StageAction(stage.id, "skipped", reason="not selected")
                continue
            key = self.cache_key(stage)
            if stage.id not in forced and self._is_cached(stage, key):
                report.actions[stage.id] = StageAction(stage.id, "cached")
                log.info("%s %s: cached", stage.id, stage.name)
                continue
            log.info("%s %s: running", stage.id, stage.name)
            seconds = self._run_stage(stage, key)
            report.actions[stage.id] = StageAction(stage.id, "ran", seconds)

        _atomic_write_json(
            self.run_dir / LAST_EXECUTION,
            {
                "started_at": started,
                "finished_at": _now(),
                "from": from_stage,
                "until": until_stage,
                "force": sorted(forced),
                "actions": {
                    sid: {"action": a.action, "seconds": round(a.seconds, 4), "reason": a.reason}
                    for sid, a in report.actions.items()
                },
            },
        )
        return report
