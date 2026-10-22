"""Bundle and import for the GPU job (tasks B5, C8).

``build_bundle`` writes, for the latest run of a corridor, the kept frames (id, download link, sha256, size) and
the weights of the detectors and of EgoBlur (face and plate blur) in the same relative layout as ``data/weights``; the
bundle is uploaded as a private Kaggle dataset. ``import_result`` copies the job's small output files to
``<data dir>/gpu/<corridor>/``, where stages S02 and S03 read them, after checking that they belong to this run's
frames and models and were blurred with the configured EgoBlur files.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from raasta.core.artefacts import read_artefact
from raasta.core.config import Config
from raasta.models.egoblur import blur_files, blur_version
from raasta.models.registry import detector_roles, model_version, sha256_of

RESULT_FILES = ("detections_raw.parquet", "privacy_boxes.parquet", "job_manifest.json")
OPTIONAL_RESULT_FILES = ("crop_labels_raw.parquet", "vehicles_raw.parquet")
BAND_ABOVE_HORIZON_PX = (
    10  # the road band starts just above the horizon and ends at the lowest bonnet point
)


def listing_urls(data_dir: Path) -> dict[str, str]:
    urls: dict[str, str] = {}
    for f in sorted((data_dir / "cache" / "mapillary_listing").glob("listing_*.parquet")):
        df = pd.read_parquet(f, columns=["image_id", "thumb_url"])
        urls.update(dict(zip(df["image_id"], df["thumb_url"], strict=True)))
    return urls


def _weights_entry(role: str, cfg: Config) -> Any:
    if role == "V":
        return cfg.models.vehicle_mask
    return cfg.models.supplements.get(role) or cfg.models.registry[role]  # type: ignore[index]


def build_bundle(
    run_dir: Path,
    cfg: Config,
    data_dir: Path,
    out_dir: Path,
    kaggle_id: str | None = None,
    urls: dict[str, str] | None = None,
) -> dict[str, Any]:
    """``urls``: where the GPU box fetches each kept frame (default: the Mapillary links of the listing cache).
    Frames of video or frame-folder corridors have no public link of their own, so the caller gives one, for
    example ``hftar:<shard>/<member>`` for keyframes of a Hugging Face WebDataset."""
    images = read_artefact("images", run_dir / "S01_ingest")
    qc = read_artefact("images_qc", run_dir / "S01_ingest")
    kept = images[images["image_id"].isin(qc.loc[qc["keep"], "image_id"])]
    urls = urls if urls is not None else listing_urls(data_dir)
    missing = sorted(set(kept["image_id"]) - set(urls))
    if missing:
        raise ValueError(f"{len(missing)} kept frames have no download link in the listing cache")
    frames = kept[["image_id", "sha256", "width", "height"]].assign(url=kept["image_id"].map(urls))
    out_dir.mkdir(parents=True, exist_ok=True)
    frames.to_parquet(out_dir / "frames.parquet")
    weights = {}
    roles = detector_roles(cfg) + (["C"] if cfg.models.registry["C"].onnx_weights else [])  # type: ignore[index]
    if cfg.models.vehicle_mask is not None:
        roles.append("V")
    for role in roles:  # the ONNX exports the app runs
        entry = _weights_entry(role, cfg)
        rel = entry.onnx_weights
        if not rel:
            raise ValueError(f"model {role} has no onnx_weights set")
        src = data_dir / "weights" / rel
        if not src.exists():
            raise ValueError(f"model {role}: ONNX file {src} does not exist")
        if sha256_of(src) != entry.onnx_sha256:
            raise ValueError(f"model {role}: ONNX file does not match the configured sha256")
        dst = out_dir / "weights" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        weights[role] = {"path": rel, "version": model_version(role, cfg)}
    # EgoBlur blurs faces and plates on the GPU box
    for role, (rel, sha) in blur_files(cfg).items():
        src = data_dir / "weights" / rel
        if not src.exists():
            raise ValueError(f"{role}: weights file {src} does not exist")
        if sha256_of(src) != sha:
            raise ValueError(f"{role}: weights file does not match the configured sha256")
        dst = out_dir / "weights" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        weights[role] = {"path": rel, "version": blur_version(cfg)}
    run_info = json.loads((run_dir / "_run.json").read_text())
    corridor = cfg.corridors.get(run_info["corridor_id"])
    cam = corridor.camera if corridor is not None else None
    band = None
    if cam is not None and cam.horizon_row is not None:
        band = {
            "frame_size": list(cam.frame_size),
            "top": cam.horizon_row - BAND_ABOVE_HORIZON_PX,
            "bottom": max(
                (y for _, y in cam.bonnet), default=cam.frame_size[1]
            ),  # no bonnet: the frame's bottom
        }
    manifest = {
        "run": run_dir.name,
        # every frame gets EgoBlur's face and plate blur on the GPU (Mapillary's own source blur is not relied on)
        "privacy": blur_version(cfg),
        "corridor": run_info["corridor_id"],
        "n_frames": len(frames),
        "weights": weights,
        "band": band,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2))
    if kaggle_id:
        (out_dir / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": kaggle_id.split("/")[1],
                    "id": kaggle_id,
                    "licenses": [{"name": "other"}],
                    "isPrivate": True,
                }
            )
        )
    return manifest


def import_result(
    src: Path, data_dir: Path, corridor_id: str, run_dir: Path, cfg: Config
) -> dict[str, Any]:
    """Check and copy the GPU job's output for ``corridor_id``; returns its manifest."""
    manifest = json.loads((src / "job_manifest.json").read_text())
    if manifest["bundle"]["run"] != run_dir.name:
        raise ValueError(
            f"the result was made for run {manifest['bundle']['run']}, not {run_dir.name}"
        )
    for role in detector_roles(cfg):
        if manifest["detectors"].get(role, {}).get("version") != model_version(role, cfg):
            raise ValueError(f"model {role} in the result is not the configured one")
    vm = cfg.models.vehicle_mask
    if vm is not None and manifest.get("vehicle_mask") != model_version("V", cfg):
        raise ValueError("the vehicle mask in the result is not the configured one")
    if manifest.get("privacy_version") != blur_version(cfg):
        raise ValueError(
            f"the result was blurred with {manifest.get('privacy_version')!r}, not the configured {blur_version(cfg)}"
        )
    clf = manifest.get("classifiers", {}).get("C")
    if clf is not None and clf != model_version("C", cfg):
        raise ValueError("classifier C in the result is not the configured one")
    qc = read_artefact("images_qc", run_dir / "S01_ingest")
    det = pd.read_parquet(src / "detections_raw.parquet")
    if not set(det["image_id"]) <= set(qc.loc[qc["keep"], "image_id"]):
        raise ValueError("the result has detections for frames this run did not keep")
    dst = data_dir / "gpu" / corridor_id
    dst.mkdir(parents=True, exist_ok=True)
    for name in RESULT_FILES:
        shutil.copy2(src / name, dst / name)
    for name in OPTIONAL_RESULT_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
        elif (dst / name).exists():
            (dst / name).unlink()  # never leave a previous job's file next to this job's results
    return manifest
