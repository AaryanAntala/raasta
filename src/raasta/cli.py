"""Command line entry point. Subcommands are added by later tasks (A4: run, perf, fixture; ...)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any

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
    from raasta.core.paths import data_dir

    return data_dir(opt)


_DataDirOpt = Annotated[
    Path | None,
    typer.Option(
        "--data-dir", help="Data directory (default: the nearest ./data holding weights or runs)."
    ),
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
        data = _data_dir(data_dir)
        cfg = load_config(config_dir, data / "corridors")
        registry = build_registry()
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
    urls_csv: Annotated[
        Path | None,
        typer.Option(
            "--urls-csv",
            exists=True,
            dir_okay=False,
            help="image_id,url per frame (video and frame-folder corridors).",
        ),
    ] = None,
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Write the frame list and model weights of the latest run for the GPU job."""
    from raasta.gpu_bundle import build_bundle

    try:
        data = _data_dir(data_dir)
        import csv

        urls = None
        if urls_csv is not None:
            urls = {
                r["image_id"]: r["url"] for r in csv.DictReader(urls_csv.read_text().splitlines())
            }
        m = build_bundle(
            _latest_run_dir(data, corridor),
            load_config(config_dir, data / "corridors"),
            data,
            out,
            kaggle_id,
            urls=urls,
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
            src,
            data,
            corridor,
            _latest_run_dir(data, corridor),
            load_config(config_dir, data / "corridors"),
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
    cfg = load_config(None, data / "corridors")
    models = [
        *cfg.models.registry.values(),
        *cfg.models.supplements.values(),
        cfg.models.vehicle_mask,
    ]
    from raasta.models.egoblur import blur_files

    # an uploaded video is analysed on the host: every configured ONNX model and EgoBlur's two files travel
    rels = [m.onnx_weights for m in models if m is not None and m.onnx_weights]
    rels += [rel for rel, _ in blur_files(cfg).values()]
    missing = [rel for rel in rels if not (data / "weights" / rel).exists()]
    if missing:
        typer.echo(
            f"error: configured weights missing under {data / 'weights'}: {missing}", err=True
        )
        raise typer.Exit(1)
    for rel in rels:
        (out / "weights" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(data / "weights" / rel, out / "weights" / rel)
    bridge = data / "weights" / "bridge_crack.onnx"  # the bridge-crack demo model (surrogate)
    if bridge.exists():
        (out / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(bridge, out / "weights" / bridge.name)
    # the tunnel lamp detector (tunnel lighting page)
    lamps = data / "weights" / "lamps" / "lamps_rfdetr_s.onnx"
    if lamps.exists():
        (out / "weights" / "lamps").mkdir(parents=True, exist_ok=True)
        shutil.copy2(lamps, out / "weights" / "lamps" / lamps.name)
    for cid in corridor:
        run_id = RunManager.latest_run(data, cid, finished=True)
        if run_id is None:
            typer.echo(f"error: no finished run for corridor {cid}", err=True)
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
        yml = data / "corridors" / f"{cid}.yaml"
        if yml.exists():  # corridors made from videos live in the data folder, not in configs/
            (out / "corridors").mkdir(parents=True, exist_ok=True)
            shutil.copy2(yml, out / "corridors" / yml.name)


# ------------------------------------------------------------------ video corridors (ADR-018)
video_app = typer.Typer(
    help="Corridors from a dashcam video and its GPS track.", no_args_is_help=True
)
app.add_typer(video_app, name="video")

STEP_LABELS = {
    "frames": "Cutting frames from the video",
    "road": "Finding the road in OpenStreetMap",
    "ingest": "Placing frames on the road and checking them",
    "privacy": "Blurring faces and number plates",
    "detect A": "Finding pavement damage",
    "detect B": "Finding traffic signs",
    "detect markings": "Finding faded lane markings",
    "detect barrier": "Finding crash barriers",
    "detect delineator": "Finding delineator posts",
    "vehicles": "Ignoring boxes on vehicles",
    "signs": "Reading sign types",
    "analysis": "Rating, forecasting, checking rules and planning works",
}


def _status_writer(path: Path | None) -> tuple[Any, Any]:
    """``(progress, finish)``: progress(step, fraction) and finish(state, **extra) update a JSON status file."""
    import json
    import time

    state: dict[str, Any] = {"state": "running", "steps": {}, "updated": time.time()}

    def write() -> None:
        if path is not None:
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(state))
            tmp.replace(path)

    def progress(step: str, fraction: float) -> None:
        state["steps"][step] = {
            "label": STEP_LABELS.get(step, step),
            "fraction": round(min(max(fraction, 0.0), 1.0), 3),
        }
        state["current"] = step
        state["updated"] = time.time()
        write()

    def finish(st: str, **extra: Any) -> None:
        state.update(state=st, updated=time.time(), **extra)
        write()

    write()
    return progress, finish


@video_app.command("add")
def video_add(
    track: Annotated[
        Path,
        typer.Option(
            "--track",
            exists=True,
            dir_okay=False,
            help="GPS track: GPX, or CSV with time, lat, lon.",
        ),
    ],
    name: Annotated[
        str, typer.Option("--name", help="Corridor name, e.g. 'SH-12 Hajipur to Muzaffarpur'.")
    ],
    video: Annotated[
        Path | None,
        typer.Option("--video", exists=True, dir_okay=False, help="Dashcam video file."),
    ] = None,
    frames_csv: Annotated[
        Path | None,
        typer.Option(
            "--frames-csv",
            exists=True,
            dir_okay=False,
            help="Instead of a video: CSV of image files and their UTC times (columns file, time).",
        ),
    ] = None,
    credit: Annotated[
        str | None, typer.Option("--credit", help="Credit line for the imagery (e.g. its licence).")
    ] = None,
    gpu_later: Annotated[
        bool,
        typer.Option(
            "--gpu-later",
            help="Stop after placing and checking the frames; detect with `raasta gpu bundle`.",
        ),
    ] = False,
    corridor_id: Annotated[
        str | None, typer.Option("--id", help="Corridor id (default: from the name).")
    ] = None,
    road_ref: Annotated[
        str | None,
        typer.Option(
            "--ref", help="OSM road reference, e.g. 'NH 48' (default: found from the track)."
        ),
    ] = None,
    hfov: Annotated[
        float,
        typer.Option("--hfov", min=30, max=170, help="Camera horizontal field of view, degrees."),
    ] = 90.0,
    offset_s: Annotated[
        float,
        typer.Option("--offset", help="Seconds to add to the video clock to match the GPS clock."),
    ] = 0.0,
    bonnet: Annotated[
        float,
        typer.Option(
            "--bonnet", min=0.0, max=0.4, help="Share of the frame height the car's bonnet covers."
        ),
    ] = 0.0,
    status_file: Annotated[
        Path | None, typer.Option("--status-file", help="Write progress here as JSON.")
    ] = None,
    delete_inputs: Annotated[
        bool, typer.Option("--delete-inputs", help="Delete the video and track afterwards.")
    ] = False,
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Create a corridor from a video and run the whole pipeline on this machine (CPU, ONNX models)."""
    from raasta.video import VideoError
    from raasta.video_corridor import create_video_corridor, process_video_corridor

    data = _data_dir(data_dir)
    progress, finish = _status_writer(status_file)
    try:
        cid = create_video_corridor(
            data, video, track, name=name, corridor_id=corridor_id, road_ref=road_ref, hfov_deg=hfov,
            offset_s=offset_s, bonnet_frac=bonnet, config_dir=config_dir, progress=progress,
            frames_index=frames_csv, imagery_credit=credit,
        )  # fmt: skip
        run = process_video_corridor(
            data, cid, config_dir=config_dir, progress=progress, stop_after_ingest=gpu_later
        )
    except (VideoError, ConfigError, RunError, StageError, ValueError, OSError) as exc:
        finish("failed", error=str(exc))
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:  # the status file must never be left at "running"
        finish("failed", error=f"unexpected error: {type(exc).__name__}: {exc}")
        raise
    finally:
        if delete_inputs:
            for p in (video, track):
                if p is not None:
                    p.unlink(missing_ok=True)
    finish("ingested" if gpu_later else "done", corridor_id=cid, run_id=run)
    typer.echo(
        f"corridor {cid} run {run}"
        + (" (frames checked; next: raasta gpu bundle)" if gpu_later else "")
    )


eval_app = typer.Typer(help="Field evaluation (PLAN §11).", no_args_is_help=True)
app.add_typer(eval_app, name="eval")


@eval_app.command("sample")
def eval_sample(
    corridor: Annotated[str, typer.Option(help="Corridor id.")],
    out: Annotated[Path, typer.Option(help="Folder for contact sheets and audit.csv.")],
    per_class: Annotated[int, typer.Option(help="Detections drawn per class.")] = 16,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    data_dir: Annotated[Path | None, typer.Option(help="Data folder.")] = None,
) -> None:
    """Draw a random sample of the latest run's detections and write contact sheets to judge them by eye."""
    from raasta.eval.audit import sample

    csv = sample(_latest_run_dir(_data_dir(data_dir), corridor), out, per_class, seed)
    typer.echo(
        f"wrote {csv}; open {csv.parent / 'review.html'} in a browser to judge the boxes (or fill verdict with tp, fp, unsure)"
    )


@eval_app.command("audit")
def eval_audit(
    corridor: Annotated[str, typer.Option(help="Corridor id.")],
    csv: Annotated[Path, typer.Option(help="The filled audit.csv.")],
    reviewer: Annotated[
        str, typer.Option(help="Who judged the crops (a person, or the AI model used).")
    ],
    metrics_dir: Annotated[Path, typer.Option(help="Where field_audit.json goes.")] = Path(
        "metrics"
    ),
    file: Annotated[
        str, typer.Option(help="Audit file name (field_audit_human.json for a person's audit).")
    ] = "field_audit.json",
    data_dir: Annotated[Path | None, typer.Option(help="Data folder.")] = None,
) -> None:
    """Per-class precision with 95 % intervals from a filled audit.csv, written to metrics/<file>."""
    from raasta.eval.audit import summarise, write_summary

    run_id = _latest_run_dir(_data_dir(data_dir), corridor).name
    summary = summarise(csv, corridor=corridor, run_id=run_id, reviewer=reviewer)
    path = write_summary(summary, metrics_dir, file)
    for cls, v in summary["per_class"].items():
        typer.echo(f"{cls:24s} n={v['n']:3d}  precision={v['precision']}  ci95={v['ci95']}")
    typer.echo(f"wrote {path}")


@eval_app.command("frames")
def eval_frames(
    corridor: Annotated[str, typer.Option(help="Corridor id.")],
    out: Annotated[Path, typer.Option(help="Folder for the frame sheets and frames.csv.")],
    n: Annotated[int, typer.Option(help="Random frames to draw.")] = 16,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    data_dir: Annotated[Path | None, typer.Option(help="Data folder.")] = None,
) -> None:
    """Random frames with pavement boxes drawn, to judge by eye whether visible distress was found."""
    from raasta.eval.audit import frame_sample

    csv = frame_sample(_latest_run_dir(_data_dir(data_dir), corridor), out, n, seed)
    typer.echo(f"wrote {csv}; verdicts: ok, partial, missed, clean, fp_only, unsure")


@eval_app.command("recall")
def eval_recall(
    corridor: Annotated[str, typer.Option(help="Corridor id.")],
    csv: Annotated[Path, typer.Option(help="The filled frames.csv.")],
    reviewer: Annotated[str, typer.Option(help="Who judged the frames.")],
    metrics_dir: Annotated[Path, typer.Option(help="Where field_recall.json goes.")] = Path(
        "metrics"
    ),
    data_dir: Annotated[Path | None, typer.Option(help="Data folder.")] = None,
) -> None:
    """Frame-level recall from a filled frames.csv, written to metrics/field_recall.json."""
    from raasta.eval.audit import frame_summary, write_frame_summary

    run_id = _latest_run_dir(_data_dir(data_dir), corridor).name
    summary = frame_summary(csv, corridor=corridor, run_id=run_id, reviewer=reviewer)
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"wrote {write_frame_summary(summary, metrics_dir)}")


@data_app.command("mapillary-collect")
def data_mapillary_collect(
    cache: Annotated[
        Path, typer.Option(help="Cache folder for images, detections and crops.")
    ] = Path("data/cache/mapillary_training"),
    per_area: Annotated[
        int, typer.Option(help="Images with a sign (and with a barrier) per area.")
    ] = 300,
    sign_types: Annotated[
        bool, typer.Option(help="Also cut sign-type crops from mapped signs.")
    ] = True,
) -> None:
    """Mapillary detections, images and sign-type crops on Indian highways (needs MAPILLARY_TOKEN)."""
    import logging

    from raasta.training.convert import mapillary_data

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its request lines carry the access token
    token = os.environ.get("MAPILLARY_TOKEN", "")
    got = mapillary_data.collect(cache, token, per_area, tell=typer.echo)
    typer.echo(f"images: {len(got.images)} in {len(got.areas)} areas")
    if sign_types:
        summary = mapillary_data.collect_sign_types(cache, token, tell=typer.echo)
        typer.echo(json.dumps(summary["counts"], indent=2))


@data_app.command("mapillary-build")
def data_mapillary_build(
    cls: Annotated[str, typer.Option("--class", help="traffic_sign or crash_barrier.")],
    out: Annotated[Path, typer.Option(help="Dataset folder to write.")],
    cache: Annotated[Path, typer.Option(help="The mapillary-collect cache.")] = Path(
        "data/cache/mapillary_training"
    ),
    dorie_root: Annotated[
        Path | None, typer.Option("--dorie", help="DORIE folder to add; omit to leave it out.")
    ] = Path("data/raw/dorie/DORIE"),
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """A single-class detector dataset from the collected Mapillary detections (plus DORIE)."""
    from raasta.training.convert import mapillary_data

    if cls not in mapillary_data.CLASS_VALUES:
        raise typer.BadParameter(f"--class must be one of {sorted(mapillary_data.CLASS_VALUES)}")
    m = mapillary_data.build_detector(cache, dorie_root, out, load_config(config_dir), cls)
    typer.echo(f"{cls}: images {dict(m.n_images)} boxes {m.boxes_per_class}")


@data_app.command("detectors")
def data_detectors(
    rdd: Annotated[
        Path, typer.Option(help="Folder with one RDD2022 country per subfolder.")
    ] = Path("data/raw/rdd2022/countries"),
    ahrv: Annotated[Path, typer.Option(help="The unpacked ahrv_dataset_v100 folder.")] = Path(
        "data/raw/ahrv/ahrv_dataset_v100"
    ),
    dorie_root: Annotated[Path, typer.Option("--dorie", help="The unpacked DORIE folder.")] = Path(
        "data/raw/dorie/DORIE"
    ),
    out: Annotated[Path, typer.Option(help="Output folder (one dataset per subfolder).")] = Path(
        "data/datasets/training_v1"
    ),
    only: Annotated[
        list[str] | None, typer.Option(help="Datasets to write (repeatable); default all.")
    ] = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Single-class training data of the detectors: faded markings, delineators, signs, barriers."""
    from raasta.training.convert import detector_data

    cfg = load_config(config_dir)
    done = detector_data.build(
        rdd, ahrv, dorie_root, out, cfg, tuple(only) if only else detector_data.DATASETS
    )
    for name, m in done.items():
        typer.echo(f"{name}: images {dict(m.n_images)} boxes {m.boxes_per_class}")


@data_app.command("model-a")
def data_model_a(
    rdd: Annotated[
        Path, typer.Option(help="Folder with one RDD2022 country per subfolder.")
    ] = Path("data/raw/rdd2022/countries"),
    svrdd: Annotated[Path, typer.Option(help="The unpacked SVRDD_YOLO folder.")] = Path(
        "data/raw/svrdd/SVRDD_YOLO"
    ),
    out: Annotated[Path, typer.Option(help="Output folder (all/ and india/ are created).")] = Path(
        "data/datasets/model_a_v3"
    ),
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Rebuild Model A v3's training data (RDD2022 street-level countries + SVRDD) and the India test split."""
    from raasta.training.convert import model_a_data

    cfg = load_config(config_dir)
    res = model_a_data.build(rdd, svrdd, out, cfg)
    summary = {
        "all": {"images": res.all.n_images, "boxes": res.all.boxes_per_class, "sha": res.all.content_sha256},
        "india": {"images": res.india.n_images, "boxes": res.india.boxes_per_class, "sha": res.india.content_sha256},
        "rdd_codes": res.rdd_codes, "unknown_codes": res.unknown_codes,
        "svrdd_dropped": res.svrdd_dropped, "svrdd_skipped": res.svrdd_skipped,
    }  # fmt: skip
    (out / "build.json").write_text(json.dumps(summary, indent=2))
    typer.echo(json.dumps(summary, indent=2))


train_app = typer.Typer(
    help="Train detectors (batch side; needs the training extras).", no_args_is_help=True
)
app.add_typer(train_app, name="train")


def _eval_set(spec: str) -> tuple[str, Path, str]:
    """``name=dataset_dir:split``."""
    name, _, rest = spec.partition("=")
    root, _, split = rest.rpartition(":")
    if not name or not root or split not in ("train", "val", "test"):
        raise typer.BadParameter(f"expected name=dataset_dir:split, got {spec!r}")
    return name, Path(root), split


@train_app.command("classifier")
def train_classifier_cmd(
    root: Annotated[
        list[Path], typer.Option(help="ImageFolder tree <root>/<split>/<sign type>/ (repeatable).")
    ],
    out: Annotated[Path, typer.Option(help="Output folder.")] = Path("data/weights/classifier_c"),
    run: Annotated[str, typer.Option(help="Run name.")] = "classifier_c_dinov2_v1",
    epochs: Annotated[int, typer.Option()] = 30,
    batch: Annotated[int, typer.Option()] = 64,
    workers: Annotated[int, typer.Option()] = 2,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Train the sign-type classifier (DINOv2-Small + linear layer), export ONNX, check parity and evaluate."""
    from raasta.training.train_classifier import ClassifierSettings, train_classifier

    cfg = load_config(config_dir)
    s = ClassifierSettings(roots=list(root), out_dir=out, run_name=run, labels=list(cfg.taxonomy.sign_types),
                           imgsz=cfg.models.registry["C"].imgsz, epochs=epochs, batch=batch, workers=workers)  # fmt: skip
    m = train_classifier(s, tell=typer.echo)
    typer.echo(
        json.dumps(
            {
                k: {"accuracy": m[k]["accuracy"], "macro_f1": m[k]["macro_f1"]}
                for k in ("val", "test")
            }
        )
    )


@train_app.command("register")
def train_register(
    role: Annotated[str, typer.Option(help="Role in models.yaml: A, B, C or a supplement name.")],
    out: Annotated[Path, typer.Option(help="The training output folder.")],
    run: Annotated[str, typer.Option(help="Run name (file stem of the outputs).")],
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Write a trained model (ONNX, native weights, sha256, validation best-F1 thresholds) into models.yaml."""
    from raasta.core.config import default_config_dir
    from raasta.training.register import register

    cfg = load_config(config_dir)
    detector = role != "C" and (role in cfg.models.supplements or role in ("A", "B"))
    written = register(config_dir or default_config_dir(), _data_dir(data_dir) / "weights", role, out, run,
                       detector=detector)  # fmt: skip
    typer.echo(json.dumps(written, indent=2))


@train_app.command("rfdetr-coco")
def train_rfdetr_coco_cmd(
    variant: Annotated[
        str, typer.Option(help="Apache-2.0 RF-DETR size: nano, small, medium or large.")
    ],
    resolution: Annotated[int, typer.Option(help="Square input size of the export.")],
    out: Annotated[
        Path, typer.Option(help="Folder for the weights copy, ONNX and manifest.")
    ] = Path("data/weights/coco"),
    parity_images: Annotated[
        Path, typer.Option(help="Folder of images for the PyTorch/ONNX parity check.")
    ] = Path("data/raw/coco/val2017"),
    n_parity: Annotated[int, typer.Option(help="Images for the parity check.")] = 20,
) -> None:
    """Export RF-DETR's released COCO weights (no training) to ONNX, e.g. for the vehicle mask, and check parity."""
    from raasta.training.train_rfdetr import export_coco_checked

    images = sorted(
        p for p in parity_images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if len(images) < n_parity:
        raise typer.BadParameter(f"{parity_images} has fewer than {n_parity} images")
    m = export_coco_checked(
        variant, resolution, out, images[:: max(1, len(images) // n_parity)][:n_parity]
    )
    typer.echo(json.dumps({k: v for k, v in m.items() if k != "environment"}, indent=2))


@train_app.command("rfdetr")
def train_rfdetr_cmd(
    data: Annotated[Path, typer.Option(help="YOLO dataset root holding data.yaml.")],
    out: Annotated[Path, typer.Option(help="Output folder for weights, ONNX and metrics.")],
    run: Annotated[str, typer.Option(help="Run name (file stem of the outputs).")],
    variant: Annotated[
        str, typer.Option(help="nano, small, medium or large (Apache-2.0 sizes).")
    ] = "small",
    resolution: Annotated[int, typer.Option(help="Square input size; a multiple of 32.")] = 640,
    epochs: Annotated[int, typer.Option()] = 50,
    batch_size: Annotated[str, typer.Option(help="Batch size or 'auto'.")] = "auto",
    grad_accum: Annotated[int, typer.Option(help="Gradient accumulation (ignored with auto).")] = 1,
    patience: Annotated[int, typer.Option(help="Early-stopping patience in epochs; 0 = off.")] = 10,
    workers: Annotated[int, typer.Option()] = 4,
    seed: Annotated[int, typer.Option()] = 0,
    thresholds_of: Annotated[
        str | None,
        typer.Option(help="Model role whose app thresholds the metrics report (e.g. A)."),
    ] = None,
    eval_set: Annotated[
        list[str] | None,
        typer.Option(help="Extra evaluation, name=dataset_dir:split (repeatable)."),
    ] = None,
    lr_scheduler: Annotated[
        str, typer.Option(help="step (RF-DETR default: flat until epoch 100) or cosine.")
    ] = "cosine",
    warmup_epochs: Annotated[float, typer.Option(help="Linear learning-rate warm-up.")] = 1.0,
    resume: Annotated[
        Path | None, typer.Option(help="Checkpoint of an interrupted run to continue from.")
    ] = None,
    finalize_from: Annotated[
        Path | None,
        typer.Option(
            help="Skip training: export, check and evaluate this checkpoint of a stopped run."
        ),
    ] = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Fine-tune RF-DETR on a converted dataset, export ONNX, check it against PyTorch and evaluate it."""
    from raasta.models.registry import class_thresholds
    from raasta.training.train_rfdetr import RfdetrSettings, finalize, train_rfdetr

    if lr_scheduler not in ("step", "cosine"):
        raise typer.BadParameter(f"--lr-scheduler must be step or cosine, got {lr_scheduler!r}")
    operating = class_thresholds(thresholds_of, load_config(config_dir)) if thresholds_of else {}
    # RF-DETR rewrites <out>/runs/<run>/last.ckpt every epoch: the file to --resume from
    extra: dict[str, Any] = {"lr_scheduler": lr_scheduler, "warmup_epochs": warmup_epochs}
    if resume is not None:
        if not resume.exists():
            raise typer.BadParameter(f"no checkpoint at {resume}")
        extra["resume"] = str(resume)
    s = RfdetrSettings(
        data=data, out_dir=out, run_name=run, variant=variant, resolution=resolution, epochs=epochs,
        batch_size=batch_size if batch_size == "auto" else int(batch_size), grad_accum_steps=grad_accum,
        early_stopping_patience=patience or None, seed=seed, workers=workers, operating=operating,
        eval_sets=[_eval_set(e) for e in eval_set or []], extra=extra,
    )  # fmt: skip
    if finalize_from is not None:
        if not finalize_from.exists():
            raise typer.BadParameter(f"no checkpoint at {finalize_from}")
        metrics = finalize(s, finalize_from, tell=typer.echo)
    else:
        metrics = train_rfdetr(s, tell=typer.echo)
    typer.echo(
        json.dumps(
            {k: v["overall"] for k, v in metrics.items() if isinstance(v, dict) and "overall" in v},
            indent=2,
        )
    )


def _contest_models(
    incumbent: Path, incumbent_imgsz: int, candidate: Path, classes: list[str], threads: int
) -> tuple[Any, Any]:
    """The retired YOLOv8 export and the RF-DETR candidate on CPU sessions, both seen through ``classes``."""
    from raasta.models.registry import sha256_of
    from raasta.models.rfdetr_onnx import RfdetrOnnxDetector, slot_classes
    from raasta.training.contest import ClassView, cpu_session
    from raasta.training.incumbent import YoloOnnxDetector, yolo_names

    inc_session = cpu_session(incumbent, threads)
    names = yolo_names(inc_session)
    if names is None:
        raise typer.BadParameter(f"{incumbent} carries no class names")
    inc = YoloOnnxDetector(f"old:{incumbent.stem}", incumbent, names, f"old-{sha256_of(incumbent)[:8]}",
                           default_conf=0.25, imgsz=incumbent_imgsz, nms_iou=0.7, max_det=300, batch=1,
                           session=inc_session)  # fmt: skip
    cand_session = cpu_session(candidate, threads)
    cand = RfdetrOnnxDetector(f"new:{candidate.stem}", candidate, slot_classes(cand_session),
                              f"new-{sha256_of(candidate)[:8]}", default_conf=0.25, max_det=300,
                              session=cand_session)  # fmt: skip
    return ClassView(inc, classes), ClassView(cand, classes)


@eval_app.command("contest")
def eval_contest(
    incumbent: Annotated[Path, typer.Option(help="ONNX export of the retired YOLOv8 model.")],
    incumbent_imgsz: Annotated[int, typer.Option(help="Input size the retired model ran at.")],
    candidate: Annotated[Path, typer.Option(help="Candidate RF-DETR ONNX file.")],
    eval_set: Annotated[list[str], typer.Option(help="name=dataset_dir:split (repeatable).")],
    timing: Annotated[str, typer.Option(help="dataset_dir:split of the frames to time.")],
    frames: Annotated[int, typer.Option(help="Frames to time (10 of them warm up).")] = 210,
    threads: Annotated[
        int, typer.Option(help="CPU threads per model; 0 = ONNX Runtime default.")
    ] = 0,
    ap_tolerance: Annotated[float, typer.Option(help="Allowed AP50 drop per class.")] = 0.0,
    max_slowdown: Annotated[float, typer.Option(help="Allowed CPU slowdown.")] = 1.5,
    out: Annotated[Path, typer.Option(help="JSON report to write.")] = Path("metrics/contest.json"),
) -> None:
    """Judge a candidate detector against the retired model it replaces: same splits (scored on the classes of the
    first set), same scoring, CPU speed. Operating precision and recall are reported at 0.25 for both."""
    from raasta.training.contest import load_frames, run_contest, split_evaluation
    from raasta.training.evaluate import dataset_classes

    sets = [_eval_set(e) for e in eval_set]
    classes = dataset_classes(sets[0][1])
    if any(dataset_classes(p) != classes for _, p, _ in sets):
        raise typer.BadParameter("every evaluation set must have the same classes")
    inc, cand = _contest_models(incumbent, incumbent_imgsz, candidate, classes, threads)
    operating = dict.fromkeys(classes, 0.25)
    root, _, split = timing.rpartition(":")
    report = run_contest(
        inc, cand, [split_evaluation(n, p, s, operating) for n, p, s in sets], operating,
        load_frames(Path(root), split, frames), ap_tolerance=ap_tolerance, max_slowdown=max_slowdown,
        tell=typer.echo,
    )  # fmt: skip
    report["eval_sets"] = [[n, str(p), s] for n, p, s in sets]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report["verdict"], indent=2))


@eval_app.command("classifier-contest")
def eval_classifier_contest(
    candidate: Annotated[
        Path, typer.Option(help="DINOv2 classifier ONNX file (raasta train classifier).")
    ],
    root: Annotated[
        list[Path], typer.Option(help="ImageFolder tree with a test split (repeatable).")
    ],
    incumbent: Annotated[
        Path, typer.Option(help="ONNX export of the retired YOLOv8 classifier.")
    ] = Path("data/weights/classifier_c/out/classifier_c_v1.onnx"),
    incumbent_imgsz: Annotated[int, typer.Option(help="Input size it ran at.")] = 128,
    split: Annotated[str, typer.Option(help="Split to score.")] = "test",
    out: Annotated[Path, typer.Option(help="JSON report to write.")] = Path(
        "metrics/contest_sign_types.json"
    ),
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Score the new sign-type classifier and the retired one on the same real crops: accuracy, macro F1, per class."""
    from raasta.models.dinov2_classifier import Dinov2OnnxClassifier
    from raasta.training.contest import cpu_session
    from raasta.training.incumbent import YoloOnnxClassifier, yolo_names
    from raasta.training.train_classifier import evaluate, list_crops

    labels = list(load_config(config_dir).taxonomy.sign_types)
    items = list_crops(root, split, labels)
    if not items:
        raise typer.BadParameter(f"no {split} crops under {root}")
    inc_session = cpu_session(incumbent)
    names = yolo_names(inc_session)
    if names is None or not set(names) <= set(labels):
        raise typer.BadParameter(f"{incumbent}: its labels {names} are not sign types")
    old = YoloOnnxClassifier(
        "old", incumbent, names, "old", imgsz=incumbent_imgsz, session=inc_session
    )
    new = Dinov2OnnxClassifier("new", candidate, labels, "new", session=cpu_session(candidate))
    report: dict[str, Any] = {"split": split, "roots": [str(r) for r in root], "n": len(items),
              "incumbent": evaluate(old, items, labels), "candidate": evaluate(new, items, labels)}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(
        json.dumps(
            {
                k: {m: report[k][m] for m in ("accuracy", "macro_f1")}
                for k in ("incumbent", "candidate")
            }
        )
    )


@eval_app.command("mask-contest")
def eval_mask_contest(
    candidate: Annotated[
        Path, typer.Option(help="RF-DETR COCO ONNX file (raasta train rfdetr-coco).")
    ],
    incumbent: Annotated[Path, typer.Option(help="ONNX export of the retired YOLOv8s.")] = Path(
        "data/weights/coco/yolov8s.onnx"
    ),
    incumbent_imgsz: Annotated[int, typer.Option(help="Input size it ran at.")] = 960,
    coco_images: Annotated[Path, typer.Option(help="COCO val2017 image folder.")] = Path(
        "data/raw/coco/val2017"
    ),
    coco_annotations: Annotated[Path, typer.Option(help="COCO instances JSON.")] = Path(
        "data/raw/coco/annotations/instances_val2017.json"
    ),
    limit: Annotated[int, typer.Option(help="First N images by id; 0 = all.")] = 0,
    timing: Annotated[str, typer.Option(help="dataset_dir:split of road frames to time.")] = (
        "data/datasets/model_a_v3/india/model_a:test"
    ),
    frames: Annotated[int, typer.Option(help="Frames to time (10 of them warm up).")] = 210,
    threads: Annotated[
        int, typer.Option(help="CPU threads per model; 0 = ONNX Runtime default.")
    ] = 0,
    ap_tolerance: Annotated[float, typer.Option(help="Allowed AP50 drop per class.")] = 0.0,
    max_slowdown: Annotated[float, typer.Option(help="Allowed CPU slowdown.")] = 1.5,
    out: Annotated[Path, typer.Option(help="JSON report to write.")] = Path(
        "metrics/contest_vehicle_mask.json"
    ),
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Judge an RF-DETR COCO model against the retired YOLOv8s vehicle mask on COCO val2017 (the vehicle classes,
    official ground truth with its crowd regions), plus CPU speed on road frames."""
    from raasta.training.contest import load_frames, run_contest
    from raasta.training.evaluate import evaluate_on_coco

    cfg = load_config(config_dir)
    vm = cfg.models.vehicle_mask
    if vm is None:
        raise typer.BadParameter("models.vehicle_mask is not configured")
    classes = list(vm.classes)
    inc, cand = _contest_models(incumbent, incumbent_imgsz, candidate, classes, threads)
    operating = dict.fromkeys(classes, vm.conf)

    def coco(det: object) -> dict[str, object]:
        return evaluate_on_coco(
            det, coco_images, coco_annotations, classes, operating, limit or None
        )

    root, _, split = timing.rpartition(":")
    report = run_contest(
        inc, cand, [("coco_val2017", coco)], operating, load_frames(Path(root), split, frames),
        ap_tolerance=ap_tolerance, max_slowdown=max_slowdown, tell=typer.echo,
    )  # fmt: skip
    report["coco"] = {"images": str(coco_images), "annotations": str(coco_annotations), "limit": limit or None,
                      "classes": classes}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report["verdict"], indent=2))


@gpu_app.command("add-supplement")
def gpu_add_supplement(
    corridor: _CorridorOpt,
    role: Annotated[
        str, typer.Option(help="Supplementary detector role from models.yaml, e.g. barrier.")
    ],
    data_dir: _DataDirOpt = None,
    config_dir: Annotated[Path | None, typer.Option("--config-dir")] = None,
) -> None:
    """Run one supplementary detector over the corridor's frames and add its boxes to the imported GPU result."""
    from raasta.models.add_supplement import add_supplement

    data = _data_dir(data_dir)
    cfg = load_config(config_dir, data / "corridors")
    run = _latest_run_dir(data, corridor)
    n = add_supplement(run, data / "gpu" / corridor, cfg, data / "weights", role)
    typer.echo(f"{role}: {n} raw boxes added for {corridor}")


@eval_app.command("findings")
def eval_findings(
    corridor: Annotated[str, typer.Option(help="Corridor id.")],
    out: Annotated[
        Path, typer.Option(help="Folder for the photos, findings.csv and findings_review.html.")
    ],
    max_items: Annotated[
        int, typer.Option(help="Gap findings to include (all critical and major first).")
    ] = 40,
    ok_items: Annotated[int, typer.Option(help="'Present' results to include as a check.")] = 8,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    data_dir: Annotated[Path | None, typer.Option(help="Data folder.")] = None,
) -> None:
    """Findings (missing signs, barriers, faded lines) with their photos, to be judged by a person."""
    from raasta.db.repo import FileRepo
    from raasta.eval.audit import findings_sample

    data = _data_dir(data_dir)
    repo = FileRepo.latest(data, load_config(None, data / "corridors"), corridor)
    csv = findings_sample(repo, repo.run_dir, out, max_items, ok_items, seed)
    typer.echo(
        f"wrote {csv}; open {csv.parent / 'findings_review.html'} in a browser, judge each card and download findings.csv"
    )


@eval_app.command("findings-audit")
def eval_findings_audit(
    corridor: Annotated[str, typer.Option(help="Corridor id.")],
    csv: Annotated[Path, typer.Option(help="The filled findings.csv.")],
    reviewer: Annotated[str, typer.Option(help="Who judged the findings.")],
    metrics_dir: Annotated[Path, typer.Option(help="Where field_findings.json goes.")] = Path(
        "metrics"
    ),
) -> None:
    """How often the findings were right, from a filled findings.csv, written to metrics/field_findings.json."""
    from raasta.eval.audit import findings_summary, write_findings_summary

    summary = findings_summary(csv, corridor=corridor, run_id="", reviewer=reviewer)
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"wrote {write_findings_summary(summary, metrics_dir)}")


if __name__ == "__main__":
    app()
