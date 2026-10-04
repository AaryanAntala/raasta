"""Command line entry point. Subcommands are added by later tasks (A4: run, perf, fixture; ...)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer
from dotenv import find_dotenv, load_dotenv

from raasta import __version__
from raasta.core.config import ConfigError, load_config, provisional_items
from raasta.core.contracts import render_contracts_markdown
from raasta.core.perf import format_perf, perf_report
from raasta.core.run import RunError, RunManager
from raasta.core.stage import StageError
from raasta.fixture import build_fixture, default_fixture_dir
from raasta.stages import build_registry

app = typer.Typer(
    name="raasta",
    help="Raasta: pavement health, road-safety compliance and budget-constrained planning.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main() -> None:
    """Raasta command line."""
    load_dotenv(find_dotenv(usecwd=True))  # tokens live in .env (git-ignored); never `source` it


@app.command()
def version() -> None:
    """Print the installed Raasta version."""
    typer.echo(__version__)


def _data_dir(opt: Path | None) -> Path:
    return opt if opt is not None else Path(os.environ.get("RAASTA_DATA_DIR", "data"))


_DataDirOpt = Annotated[
    Path | None, typer.Option("--data-dir", help="Data directory (default: ./data).")
]
_CorridorOpt = Annotated[str, typer.Option("--corridor", help="Corridor id (configs/corridors/).")]


@app.command("run")
def run_pipeline(
    corridor: _CorridorOpt,
    from_stage: Annotated[
        str | None, typer.Option("--from", help="Run this stage and everything downstream.")
    ] = None,
    until_stage: Annotated[
        str | None, typer.Option("--until", help="Run up to and including this stage.")
    ] = None,
    force: Annotated[
        list[str] | None, typer.Option("--force", help="Stage id to re-run even if cached ('all').")
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run", help="Reuse this run id ('latest' = newest for the corridor)."),
    ] = None,
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Run the pipeline stages for a corridor with content-hash caching."""
    try:
        cfg = load_config(config_dir)
        registry = build_registry()
        data = _data_dir(data_dir)
        wanted = run_id
        if wanted == "latest" or (wanted is None and from_stage is not None):
            wanted = RunManager.latest_run(data, corridor)
            if wanted is None:
                raise RunError(
                    f"no earlier run for corridor {corridor!r}; run without --from first"
                )
        if len(registry) == 0:
            typer.echo("no stages are registered yet")
            return
        manager = RunManager(data, registry, cfg, corridor, run_id=wanted)
        report = manager.execute(from_stage=from_stage, until_stage=until_stage, force=force or [])
    except (ConfigError, RunError, StageError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"run {report.run_id}")
    for stage in registry:
        a = report.actions[stage.id]
        secs = f"{a.seconds:6.2f}s" if a.action == "ran" else ""
        typer.echo(f"  {stage.id}  {stage.name:<14} {a.action:<8} {secs}")


@app.command("perf")
def perf(
    corridor: _CorridorOpt,
    run_id: Annotated[str | None, typer.Option("--run", help="Run id (default: latest).")] = None,
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Print stage timings against the PLAN §7 budgets."""
    try:
        cfg = load_config(config_dir)
        data = _data_dir(data_dir)
        wanted = run_id if run_id not in (None, "latest") else RunManager.latest_run(data, corridor)
        if wanted is None:
            raise RunError(f"no run found for corridor {corridor!r}")
        rows, groups = perf_report(data / "runs" / wanted, build_registry(), cfg)
    except (ConfigError, RunError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"run {wanted}")
    typer.echo(format_perf(rows, groups))


config_app = typer.Typer(help="Inspect and validate configuration.", no_args_is_help=True)
app.add_typer(config_app, name="config")

_DirOpt = Annotated[
    Path | None,
    typer.Option("--dir", help="Config directory (default: ./configs or $RAASTA_CONFIG_DIR)."),
]


@config_app.command("validate")
def config_validate(config_dir: _DirOpt = None) -> None:
    """Validate every config file and print a short summary."""
    try:
        cfg = load_config(config_dir)
    except ConfigError as exc:
        typer.echo(f"INVALID\n{exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"OK: {len(cfg.rules.rules)} rules, {len(cfg.treatments.treatments)} treatments, "
        f"{len(cfg.costs.items)} cost items, corridors: {', '.join(sorted(cfg.corridors))}"
    )


@config_app.command("audit")
def config_audit(config_dir: _DirOpt = None) -> None:
    """List every still-provisional value: the verification backlog (PLAN Appendix B)."""
    try:
        cfg = load_config(config_dir)
    except ConfigError as exc:
        typer.echo(f"INVALID\n{exc}", err=True)
        raise typer.Exit(code=1) from exc
    items = provisional_items(cfg)
    for path, source in items:
        typer.echo(f"{path}\t{source}")
    typer.echo(f"\n{len(items)} provisional values")


fixture_app = typer.Typer(help="Synthetic test corridor.", no_args_is_help=True)
app.add_typer(fixture_app, name="fixture")


@fixture_app.command("build")
def fixture_build(
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output folder (default: tests/fixtures/synthetic_corridor)."),
    ] = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Generate the deterministic synthetic corridor fixture."""
    try:
        cfg = load_config(config_dir)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    target = build_fixture(out, cfg)
    typer.echo(f"wrote fixture to {target or default_fixture_dir()}")


docs_app = typer.Typer(help="Generate documentation from code.", no_args_is_help=True)
app.add_typer(docs_app, name="docs")


@docs_app.command("contracts")
def docs_contracts(
    out: Annotated[Path, typer.Option("--out", help="Output file.")] = Path("docs/contracts.md"),
) -> None:
    """Write docs/contracts.md from the artefact contracts."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_contracts_markdown() + "\n", encoding="utf-8")
    typer.echo(f"wrote {out}")


if __name__ == "__main__":
    app()


corridor_app = typer.Typer(help="Corridor selection.", no_args_is_help=True)
app.add_typer(corridor_app, name="corridor")


@corridor_app.command("score")
def corridor_score(
    candidates: Annotated[Path, typer.Option("--candidates")] = Path(
        "configs/corridors/candidates.yaml"
    ),
    out_dir: Annotated[Path, typer.Option("--out")] = Path("reports"),
    only: Annotated[list[str] | None, typer.Option("--only", help="Score only these ids.")] = None,
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Score candidate corridors by Mapillary coverage and write reports/corridor_scores.md."""
    from raasta.corridor_score import load_candidates, score_all, write_report
    from raasta.sources.mapillary import MapillarySource

    try:
        cfg = load_config(config_dir)
        cands = [c for c in load_candidates(candidates) if not only or c.id in only]
        data = _data_dir(data_dir)
        source = MapillarySource(data / "cache" / "mapillary_listing")
        scores = score_all(cands, cfg, source, data / "cache" / "osm")
    except (ConfigError, RuntimeError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    md, _ = write_report(scores, cfg, out_dir)
    for s in scores:
        typer.echo(
            f"{s.id}: {s.status}, longest 80% stretch {s.stretch_km:.1f} km, covered {s.covered_pct:.0f}%"
        )
    typer.echo(f"report: {md}")


data_app = typer.Typer(help="Training data.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("convert-rdd2022")
def convert_rdd2022(
    src: Annotated[
        Path,
        typer.Option("--src", help="Folder holding <Country>/train/{images,annotations/xmls}."),
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Output folder (model_a/ and model_b/ are created).")
    ],
    seed: Annotated[int, typer.Option("--seed")] = 0,
    background: Annotated[
        float, typer.Option("--background", help="Share of empty images kept for Model A.")
    ] = 0.1,
    only: Annotated[list[str] | None, typer.Option("--only", help="Countries to include.")] = None,
    copy: Annotated[
        bool, typer.Option("--copy/--link", help="Copy images instead of symlinking.")
    ] = False,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Convert RDD2022 to YOLO datasets for Model A (pavement) and Model B (faded markings)."""
    from raasta.training.convert import rdd2022

    try:
        cfg = load_config(config_dir)
        manifests = rdd2022.convert(
            src, out, cfg, seed=seed, background_fraction=background, only=only or (), link=not copy
        )
    except (ConfigError, rdd2022.ConvertError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    for role, m in manifests.items():
        typer.echo(
            f"model {role}: {sum(m.n_images.values())} images {m.n_images}, boxes {m.boxes_per_class}"
        )
    typer.echo(f"dropped classes: {next(iter(manifests.values())).dropped_classes}")


gpu_app = typer.Typer(
    help="GPU job: bundle the frames and weights, import the results.", no_args_is_help=True
)
app.add_typer(gpu_app, name="gpu")


def _latest_run_dir(data: Path, corridor: str) -> Path:
    run_id = RunManager.latest_run(data, corridor)
    if run_id is None:
        raise RunError(f"no run for corridor {corridor!r}; run S01 first")
    return data / "runs" / run_id


@gpu_app.command("bundle")
def gpu_bundle(
    corridor: _CorridorOpt,
    out: Annotated[
        Path,
        typer.Option(
            "--out", help="Bundle folder to write (upload it as a private Kaggle dataset)."
        ),
    ],
    kaggle_id: Annotated[
        str | None, typer.Option("--kaggle-id", help="owner/slug for dataset-metadata.json")
    ] = None,
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Write the frame list and model weights of the latest run for the GPU job."""
    from raasta.gpu_bundle import build_bundle

    try:
        data = _data_dir(data_dir)
        m = build_bundle(
            _latest_run_dir(data, corridor), load_config(config_dir), data, out, kaggle_id
        )
    except (ConfigError, RunError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"bundle for run {m['run']}: {m['n_frames']} frames, models {m['weights']}")


@gpu_app.command("import")
def gpu_import(
    corridor: _CorridorOpt,
    src: Annotated[Path, typer.Option("--src", help="Folder with the GPU job's output files.")],
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Check the GPU job's output against the latest run and copy it where S02 and S03 read it."""
    from raasta.gpu_bundle import import_result

    try:
        data = _data_dir(data_dir)
        m = import_result(
            src, data, corridor, _latest_run_dir(data, corridor), load_config(config_dir)
        )
    except (ConfigError, RunError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(
        f"imported: {m['n_downloaded']} of {m['n_frames']} frames, {m['n_detections']} raw boxes, privacy: {m['privacy_engine']}"
    )


api_app = typer.Typer(help="The web API.", no_args_is_help=True)
app.add_typer(api_app, name="api")


@api_app.command("openapi")
def api_openapi(
    out: Annotated[Path, typer.Option("--out")] = Path("docs/openapi.json"),
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Write the OpenAPI schema (the contract the frontend is built against)."""
    import json

    from raasta.api.app import create_app

    schema = create_app(_data_dir(data_dir), load_config(config_dir), []).openapi()
    out.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {out} ({len(schema['paths'])} paths)")


@api_app.command("serve")
def api_serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
) -> None:
    """Serve the API (settings from RAASTA_DATA_DIR, RAASTA_CORRIDORS, RAASTA_CORS_ORIGINS, RAASTA_ENV)."""
    import uvicorn

    uvicorn.run("raasta.api.app:app_from_env", host=host, port=port, factory=True)


@api_app.command("pack")
def api_pack(
    corridor: Annotated[
        list[str], typer.Option("--corridor", help="Corridor id; repeat for several.")
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Serving data folder (becomes RAASTA_DATA_DIR).")
    ],
    data_dir: _DataDirOpt = None,
) -> None:
    """Copy the latest finished run of each corridor into a serving folder (no raw frames, no raw paths)."""
    import shutil

    import pandas as pd

    from raasta.core.artefacts import read_artefact, write_artefact

    data = _data_dir(data_dir)
    for cid in corridor:
        run_id = RunManager.latest_run(data, cid)
        if run_id is None:
            typer.echo(f"error: no run for corridor {cid}", err=True)
            raise typer.Exit(1)
        src, dst = data / "runs" / run_id, out / "runs" / run_id
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        images = read_artefact("images", dst / "S01_ingest")
        write_artefact(
            "images", pd.DataFrame(images.assign(local_path="")), dst / "S01_ingest"
        )  # raw-cache paths stay home
        size = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
        typer.echo(f"{cid}: run {run_id}, {size:.0f} MB")
