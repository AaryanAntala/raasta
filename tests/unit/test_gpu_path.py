"""GPU job, bundle/import checks, the blur and detection stages' real-mode logic (tasks B5, C8). No GPU needed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from raasta.core.config import Config, default_config_dir, load_config
from raasta.models import batch_job, registry
from raasta.models.base import Detection
from raasta.models.batch_job import blur_boxes, download_frames, run_job
from raasta.stages.s03_detect import bonnet_limit, select_detections


@pytest.fixture(scope="module")
def cfg() -> Config:
    """The project config without the vehicle mask (its COCO weights are not part of these tests' bundles)."""
    c = load_config(default_config_dir())
    return c.model_copy(
        update={"models": c.models.model_copy(update={"vehicle_mask": None, "supplements": {}})}
    )


def jpg_bytes(value: int, w: int = 64, h: int = 48) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


# ------------------------------------------------------------------ download and blur
def test_download_checks_hashes(tmp_path: Path) -> None:
    good, other = jpg_bytes(10), jpg_bytes(200)
    frames = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "url": ["u/a", "u/b", "u/c"],
            "sha256": [hashlib.sha256(good).hexdigest(), hashlib.sha256(good).hexdigest(), "0"],
        }
    )

    def get(url: str) -> bytes:
        if url == "u/c":
            raise OSError("gone")
        return good if url == "u/a" else other

    got = download_frames(frames, tmp_path, get)
    assert set(got) == {"a"}  # b has the wrong bytes, c failed to download


def test_blur_boxes_changes_only_the_box() -> None:
    rng = np.random.default_rng(0)
    img = (rng.random((100, 200, 3)) * 255).astype(np.uint8)
    before = img.copy()
    blur_boxes(
        img, [(20, 20, 60, 50), (190, 95, 400, 300), (5, 5, 6, 6)]
    )  # inside, clipped at the edge, tiny
    changed = np.any(img != before, axis=2)
    assert changed[20:50, 20:60].mean() > 0.9 and not changed[60:, 70:180].any()
    assert changed[95:, 190:].any()  # the box running off the image is clipped, not skipped


# ------------------------------------------------------------------ the job with fake detectors
SIZES = {"A": 640, "B": 960}  # the size each fake detector was "exported" at


class FakeDet:
    def __init__(self, role: str, classes: list[str]) -> None:
        self.name, self.version, self.classes, self.imgsz = (
            role,
            f"{role}-test",
            classes,
            SIZES[role],
        )

    def predict(self, paths: list[Path], conf: dict[str, float]) -> list[list[Detection]]:
        assert set(conf.values()) == {batch_job.RAW_FLOOR}
        return [
            [Detection(p.stem, self.name, 0, self.classes[0], 0.5 + self.imgsz / 1e4, (1, 2, 3, 4))]
            for p in paths
        ]


def test_run_job_writes_small_results(
    cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = jpg_bytes(90)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    pd.DataFrame(
        {
            "image_id": ["f1", "f2"],
            "url": ["x1", "x2"],
            "sha256": [hashlib.sha256(body).hexdigest()] * 2,
            "width": 64,
            "height": 48,
        }
    ).to_parquet(bundle / "frames.parquet")
    (bundle / "bundle_manifest.json").write_text(json.dumps({"run": "r1"}))
    monkeypatch.setattr(
        batch_job,
        "load_detector",
        lambda role, c, w: FakeDet(role, registry.expected_classes(role, cfg)),
    )
    privacy = lambda img: [("face", 0.9, (1.0, 1.0, 20.0, 20.0))]  # noqa: E731
    m = run_job(
        bundle,
        cfg,
        tmp_path / "out",
        get=lambda u: body,
        privacy=privacy,
        privacy_engine="egoblur_gen2",
    )
    det = pd.read_parquet(tmp_path / "out" / "detections_raw.parquet")
    assert len(det) == 2 * 2 and sorted(det.groupby(["model", "imgsz"]).size().index) == [
        ("A", 640),
        ("B", 960),
    ]  # each detector at its own export size
    assert (
        m["n_downloaded"] == 2
        and m["privacy_engine"] == "egoblur_gen2"
        and m["n_privacy_boxes"] == 2
    )
    assert (
        m["detectors"]["A"] == {"version": "A-test", "imgsz": [640], "band": False}
        and m["bundle"]["run"] == "r1"
    )


# ------------------------------------------------------------------ bonnet and selection
def test_bonnet_limit_interpolates_and_scales() -> None:
    poly = [(0.0, 900.0), (960.0, 860.0), (1920.0, 960.0)]
    assert list(bonnet_limit(np.array([0.0, 480.0, 1920.0]), poly, 1.0, 1.0)) == [
        900.0,
        880.0,
        960.0,
    ]
    assert (
        bonnet_limit(np.array([480.0]), poly, 0.5, 0.5)[0] == 430.0
    )  # half-size frame: column 480 is full-size 960, where the edge is at 860
    assert np.isinf(bonnet_limit(np.array([5.0]), [], 1.0, 1.0)).all()


def test_select_detections_applies_size_thresholds_and_bonnet() -> None:
    from raasta.core.config import CameraGeometry

    def row(model: str, imgsz: int, cls: str, score: float, y1: float, y2: float) -> dict[str, Any]:
        return {"image_id": "i", "model": model, "imgsz": imgsz, "class_id": 0, "class_name": cls, "score": score,
                "x1": 900.0, "y1": y1, "x2": 1000.0, "y2": y2, "model_version": f"{model}-x"}  # fmt: skip

    raw = pd.DataFrame([
        row("A", 640, "pothole", 0.6, 700, 760),  # kept
        row("A", 1280, "pothole", 0.9, 700, 760),  # another inference size
        row("A", 640, "alligator_crack", 0.3, 700, 760),  # below its threshold
        row("A", 640, "pothole", 0.8, 880, 940),  # centred on the bonnet
        row("B", 960, "traffic_sign", 0.2, 300, 360),  # kept: above the sign threshold
    ])  # fmt: skip
    cam = CameraGeometry(bonnet=[(0, 900), (1920, 900)])
    sizes = pd.DataFrame({"image_id": ["i"], "width": [1920], "height": [1080]})
    out = select_detections(
        raw,
        {"A": {"pothole": 0.5, "alligator_crack": 0.4}, "B": {"traffic_sign": 0.15}},
        {"A": 640, "B": 960},
        sizes,
        cam,
    )
    assert list(zip(out["class_name"], out["score"], strict=True)) == [
        ("pothole", 0.6),
        ("traffic_sign", 0.2),
    ]
    assert list(out["det_id"]) == ["det_0000000", "det_0000001"] and "imgsz" not in out.columns
    assert (
        len(
            select_detections(
                raw,
                {"A": {"pothole": 0.5, "alligator_crack": 0.4}, "B": {"traffic_sign": 0.15}},
                {"A": 640, "B": 960},
            )
        )
        == 3
    )  # no camera: no cut


# ------------------------------------------------------------------ bundle and import
def test_bundle_and_import_refuse_mismatches(cfg: Config, tmp_path: Path) -> None:
    from raasta.core.artefacts import write_artefact
    from raasta.gpu_bundle import build_bundle, import_result, model_version
    from raasta.models.egoblur import blur_version

    data = tmp_path / "data"
    run = data / "runs" / "r1"
    (run / "S01_ingest").mkdir(parents=True)
    (run / "_run.json").write_text(json.dumps({"corridor_id": "c1"}))
    images = pd.DataFrame([{
        "image_id": "f1", "source": "mapillary", "sequence_id": "s", "captured_at": pd.Timestamp("2025-01-01", tz="UTC"), "lon": 77.0, "lat": 28.0,
        "heading_deg": 90.0, "position_is_computed": True, "camera_type": "perspective", "fx": None, "fy": None, "cx": None, "cy": None,
        "k1": None, "k2": None, "width": 64, "height": 48, "make": None, "model": None, "quality_score": None, "local_path": "x", "sha256": "ab",
    }])  # fmt: skip
    qc = pd.DataFrame(
        [
            {
                "image_id": "f1",
                "keep": True,
                "reason": None,
                "blur_var": 1.0,
                "chainage_m": 0.0,
                "offset_m": 0.0,
                "heading_delta_deg": 0.0,
                "bin_id": 0,
                "is_night": False,
            }
        ]
    )
    write_artefact("images", images, run / "S01_ingest")
    write_artefact("images_qc", qc, run / "S01_ingest")
    with pytest.raises(ValueError, match="no download link"):
        build_bundle(run, cfg, data, tmp_path / "b")
    listing = data / "cache" / "mapillary_listing"
    listing.mkdir(parents=True)
    pd.DataFrame({"image_id": ["f1"], "thumb_url": ["http://x"]}).to_parquet(
        listing / "listing_1.parquet"
    )
    weights: dict[str, Any] = {}
    for role in ("A", "B", "C"):  # C has an ONNX export configured, so it travels in the bundle
        p = data / "weights" / f"{role}.onnx"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(role.encode())
        weights[role] = cfg.models.registry[role].model_copy(
            update={
                "onnx_weights": f"{role}.onnx",
                "onnx_sha256": hashlib.sha256(role.encode()).hexdigest(),
            }
        )  # type: ignore[index]
    cfg2 = cfg.model_copy(
        update={
            "models": cfg.models.model_copy(update={"registry": {**cfg.models.registry, **weights}})
        }
    )
    with pytest.raises(ValueError, match="blur_face"):  # the EgoBlur files travel in the bundle too
        build_bundle(run, cfg2, data, tmp_path / "b")
    blur = cfg.models.blur
    for kind, part in (("face", blur.face), ("plate", blur.plate)):
        p = data / "weights" / "egoblur" / f"{kind}.jit"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(kind.encode())
        fake = part.model_copy(
            update={
                "weights": f"egoblur/{kind}.jit",
                "sha256": hashlib.sha256(kind.encode()).hexdigest(),
            }
        )
        blur = blur.model_copy(update={kind: fake})
    cfg2 = cfg2.model_copy(update={"models": cfg2.models.model_copy(update={"blur": blur})})
    m = build_bundle(run, cfg2, data, tmp_path / "b", "me/bundle-c1")
    assert (
        m["corridor"] == "c1"
        and m["n_frames"] == 1
        and (tmp_path / "b" / "weights" / "A.onnx").exists()
    )
    assert (tmp_path / "b" / "weights" / "egoblur" / "plate.jit").exists()
    assert (
        m["privacy"] == blur_version(cfg2)
        and m["weights"]["blur_face"]["path"] == "egoblur/face.jit"
    )
    assert json.loads((tmp_path / "b" / "dataset-metadata.json").read_text())["isPrivate"] is True
    res = tmp_path / "res"
    res.mkdir()
    pd.DataFrame({"image_id": ["f1"]}).to_parquet(res / "detections_raw.parquet")
    pd.DataFrame({"image_id": []}).to_parquet(res / "privacy_boxes.parquet")
    good = {
        "bundle": {"run": "r1"},
        "detectors": {r: {"version": model_version(r, cfg2)} for r in ("A", "B")},
        "privacy_version": blur_version(cfg2),
    }
    (res / "job_manifest.json").write_text(json.dumps(good))
    import_result(res, data, "c1", run, cfg2)
    assert (data / "gpu" / "c1" / "detections_raw.parquet").exists()
    (res / "job_manifest.json").write_text(json.dumps({**good, "bundle": {"run": "other"}}))
    with pytest.raises(ValueError, match="run other"):
        import_result(res, data, "c1", run, cfg2)
    (res / "job_manifest.json").write_text(
        json.dumps({**good, "detectors": {"A": {"version": "A-old"}, "B": good["detectors"]["B"]}})
    )
    with pytest.raises(ValueError, match="model A"):
        import_result(res, data, "c1", run, cfg2)
    (res / "job_manifest.json").write_text(json.dumps({**good, "privacy_version": None}))
    with pytest.raises(ValueError, match="blurred with None"):
        import_result(res, data, "c1", run, cfg2)
    (res / "job_manifest.json").write_text(json.dumps(good))
    pd.DataFrame({"image_id": ["zzz"]}).to_parquet(res / "detections_raw.parquet")
    with pytest.raises(ValueError, match="did not keep"):
        import_result(res, data, "c1", run, cfg2)
    assert SimpleNamespace


# ------------------------------------------------------------------ road-band tiles (detection improvement 2)
def test_band_tiles_cover_the_band_with_overlap() -> None:
    from raasta.models.batch_job import band_tiles

    tiles = band_tiles(1920, 1080, 645, 975)
    assert [t[0] for t in tiles] == [0, 480, 960, 1280] and all(t[2] - t[0] == 640 for t in tiles)
    assert all(
        (t[1], t[3]) == (645, 975) for t in tiles
    )  # one row: the band is shorter than a tile
    covered = np.zeros(1920, bool)
    for x0, _, x1, _ in tiles:
        covered[x0:x1] = True
    assert covered.all()
    tall = band_tiles(1000, 2000, 0, 1500)
    assert sorted({t[1] for t in tall}) == [0, 480, 860] and max(t[3] for t in tall) == 1500
    assert band_tiles(1920, 1080, 900, 800) == []


def test_tile_hits_are_merged_per_class() -> None:
    from raasta.models.batch_job import merge_tile_hits

    hits = [
        (0, 0.9, (100.0, 10.0, 200.0, 60.0)),
        (0, 0.7, (105.0, 10.0, 205.0, 60.0)),
        (1, 0.6, (100.0, 10.0, 200.0, 60.0)),
    ]
    assert merge_tile_hits(hits) == [
        hits[0],
        hits[2],
    ]  # the duplicate from the next tile goes; another class stays
    assert merge_tile_hits([]) == []


class FakeBandDet(FakeDet):
    def predict_arrays(
        self, arrays: list[Any], ids: list[str], conf: dict[str, float]
    ) -> list[list[Detection]]:
        out = []
        for a, i in zip(arrays, ids, strict=True):
            out.append(
                [Detection(i, self.name, 0, self.classes[0], 0.8, (10.0, 5.0, 60.0, 25.0))]
                if a.shape[1] == 640
                else []
            )
        return out


class FakeClf:
    version = "C-test"

    def predict(self, crops: list[Any]) -> list[tuple[str, float]]:
        assert all(c.shape == (128, 128, 3) for c in crops)  # the shared training crop
        return [("curve_left", 0.9) for _ in crops]


def test_run_job_band_and_classifier(
    cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = jpg_bytes(90, 1920, 1080)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    pd.DataFrame(
        {
            "image_id": ["f1"],
            "url": ["x"],
            "sha256": [hashlib.sha256(body).hexdigest()],
            "width": 1920,
            "height": 1080,
        }
    ).to_parquet(bundle / "frames.parquet")
    (bundle / "bundle_manifest.json").write_text(
        json.dumps({"run": "r1", "band": {"frame_size": [1920, 1080], "top": 645, "bottom": 975}})
    )
    monkeypatch.setattr(
        batch_job,
        "load_detector",
        lambda role, c, w: FakeBandDet(role, registry.expected_classes(role, cfg)),
    )
    monkeypatch.setattr(batch_job, "load_classifier", lambda role, c, w: FakeClf())
    m = run_job(
        bundle,
        cfg,
        tmp_path / "out",
        get=lambda u: body,
        privacy=lambda img: [],
        privacy_engine="egoblur_gen2",
        band_roles=("A",),
        classify=True,
    )
    det = pd.read_parquet(tmp_path / "out" / "detections_raw.parquet")
    band = det[det["mode"] == "band"]
    assert len(band) == 4 and sorted(band["x1"]) == [
        10.0,
        490.0,
        970.0,
        1290.0,
    ]  # one per tile, in frame coordinates
    assert set(band["y1"]) == {650.0} and det["raw_id"].is_unique
    crops = pd.read_parquet(tmp_path / "out" / "crop_labels_raw.parquet")
    signs = det[det["class_name"] == "traffic_sign"]
    assert set(crops["raw_id"]) == set(signs["raw_id"]) and set(crops["label"]) == {"curve_left"}
    assert m["classifiers"] == {"C": "C-test"} and m["detectors"]["A"]["band"] is True
    (bundle / "bundle_manifest.json").write_text(json.dumps({"run": "r1"}))
    with pytest.raises(ValueError, match="camera geometry"):
        run_job(
            bundle,
            cfg,
            tmp_path / "out2",
            get=lambda u: body,
            privacy=lambda img: [],
            privacy_engine="egoblur_gen2",
            band_roles=("A",),
        )


def test_select_detections_keeps_the_configured_mode_and_attaches_labels() -> None:
    from raasta.stages.s03_detect import attach_crop_labels

    def row(
        rid: str, mode: str, cls: str = "pothole", model: str = "A", imgsz: int = 640
    ) -> dict[str, Any]:
        return {"raw_id": rid, "image_id": "i", "model": model, "mode": mode, "imgsz": imgsz, "class_id": 0, "class_name": cls,
                "score": 0.9, "x1": 1.0, "y1": 1.0, "x2": 5.0, "y2": 5.0, "model_version": "v"}  # fmt: skip

    raw = pd.DataFrame(
        [row("r1", "full"), row("r2", "band"), row("r3", "full", "traffic_sign", "B", 960)]
    )
    thr = {"A": {"pothole": 0.5}, "B": {"traffic_sign": 0.5}}
    out = select_detections(raw, thr, {"A": 640, "B": 960}, modes={"A": "band", "B": "full"})
    assert list(out["raw_id"]) == ["r2", "r3"]
    crops = pd.DataFrame(
        {
            "raw_id": ["r3", "r1"],
            "image_id": "i",
            "classifier": "C",
            "label": ["chevron", "x"],
            "score": 0.8,
            "model_version": "c",
        }
    )
    lab = attach_crop_labels(out, crops)
    assert (
        list(lab["label"]) == ["chevron"]
        and lab["det_id"].iloc[0] == out.set_index("raw_id").loc["r3", "det_id"]
    )
    assert attach_crop_labels(out, pd.DataFrame()).empty
    legacy = raw.drop(columns=["mode", "raw_id"])  # results from before band inference
    assert (
        len(select_detections(legacy, thr, {"A": 640, "B": 960})) == 3
    )  # every legacy row counts as full-frame


def test_inference_mode_is_configurable_per_model(cfg: Config) -> None:
    assert {r: cfg.models.registry[r].inference for r in ("A", "B")} == {"A": "full", "B": "full"}  # type: ignore[index]
    entry = cfg.models.registry["A"].model_copy(update={"inference": "band"})  # type: ignore[index]
    assert entry.inference == "band"
    from pydantic import ValidationError

    from raasta.core.config import ModelEntry

    with pytest.raises(ValidationError):
        ModelEntry(**{**cfg.models.registry["A"].model_dump(), "inference": "tiles"})  # type: ignore[index]
