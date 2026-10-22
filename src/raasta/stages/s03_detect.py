"""S03 detection (PLAN §8.4; task C8).

Fixture mode copies the synthetic detections. Real mode reads the GPU job's raw boxes (every box above a low
floor, at each inference size that was run), keeps those of the configured size, applies the per-class
operating thresholds from ``models.yaml`` and drops boxes centred on the car's own bonnet (the outline measured
for the corridor, ``corridor.camera.bonnet``; ADR-015). Sign types come from Classifier C when the GPU job ran it (``crop_labels_raw.parquet``); D and E are not trained yet.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from raasta.core.artefacts import read_artefact
from raasta.core.config import CameraGeometry, Config, VehicleMask
from raasta.core.contracts import columns
from raasta.core.stage import RunContext, Stage, StageError
from raasta.models.registry import class_thresholds, detector_roles
from raasta.stages._fixture_source import fixture_cache_key, fixture_dir, is_fixture
from raasta.stages._gpu_source import gpu_cache_key, gpu_dir, gpu_file, gpu_manifest

FILES = (
    "detections_raw.parquet",
    "job_manifest.json",
    "crop_labels_raw.parquet",
    "vehicles_raw.parquet",
)


def bonnet_limit(
    x: np.ndarray, polyline: list[tuple[float, float]], scale_x: float, scale_y: float
) -> np.ndarray:
    """Row of the bonnet's top edge at each column ``x`` (pixels of the image), ``inf`` without a polyline."""
    if not polyline:
        return np.full(len(x), np.inf)
    px = np.array([p[0] for p in polyline]) * scale_x
    py = np.array([p[1] for p in polyline]) * scale_y
    return np.interp(x, px, py)


def select_detections(
    raw: pd.DataFrame,
    thresholds: dict[str, dict[str, float]],
    imgsz: dict[str, int],
    sizes: pd.DataFrame | None = None,
    camera: CameraGeometry | None = None,
    modes: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Apply inference mode and size, thresholds and the bonnet cut.

    Returns rows in the ``detections`` contract plus ``raw_id`` (to attach crop labels; dropped before writing).
    """
    raw = raw.copy()
    if "mode" not in raw:
        raw["mode"] = "full"  # results from before band inference existed
    if "raw_id" not in raw:
        raw["raw_id"] = [f"r{k:08d}" for k in range(len(raw))]
    keep = np.zeros(len(raw), dtype=bool)
    for role, size in imgsz.items():
        mode = (modes or {}).get(role, "full")
        sel = (raw["model"] == role) & (raw["imgsz"] == size) & (raw["mode"] == mode)
        thr = raw.loc[sel, "class_name"].map(thresholds[role])
        keep[sel.to_numpy()] = (raw.loc[sel, "score"] >= thr).to_numpy()
    out = raw[keep].copy()
    if camera is not None and camera.bonnet and sizes is not None and len(out):
        dims = sizes.set_index("image_id").loc[out["image_id"], ["width", "height"]].to_numpy(float)
        cx = ((out["x1"] + out["x2"]) / 2.0).to_numpy()
        cy = ((out["y1"] + out["y2"]) / 2.0).to_numpy()
        fw, fh = camera.frame_size
        limit = np.full(len(out), np.inf)
        for w, h in {tuple(d) for d in dims}:  # usually one frame size per corridor
            m = (dims[:, 0] == w) & (dims[:, 1] == h)
            limit[m] = bonnet_limit(cx[m], camera.bonnet, w / fw, h / fh)
        out = out[cy < limit]  # a box centred on the bonnet is the car itself or a reflection on it
    out = out.sort_values(
        ["image_id", "model", "class_id", "score", "x1"], ascending=[True, True, True, False, True]
    ).reset_index(drop=True)
    out["det_id"] = [f"det_{k:07d}" for k in range(len(out))]
    return out[[*(c.name for c in columns("detections")), "raw_id"]]


def merge_supplements(
    det: pd.DataFrame,
    cfg: Config,
    imagery: str | None = None,
    skipped: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Report supplementary detectors' boxes as their parent model's (ADR-017): the parent's own boxes of the
    classes a supplement covers are dropped, and the supplement's rows take the parent's model id and class id.
    ``skipped``: detectors the job did not run because all their boxes would be dropped here anyway; they still
    count as present, so the parent's boxes of their classes are dropped exactly as if they had run."""
    sups = {n: s for n, s in cfg.models.supplements.items() if n in set(det["model"]) | skipped}
    if not sups:
        return det
    ids = {"A": cfg.taxonomy.model_a.ids(), "B": cfg.taxonomy.model_b.ids()}
    drop = np.zeros(len(det), dtype=bool)
    for name, s in sups.items():
        good = [c for c in s.classes if c not in s.untrained_classes]
        drop |= ((det["model"] == s.adds_to) & det["class_name"].isin(good)).to_numpy()
        drop |= (
            (det["model"] == name) & ~det["class_name"].isin(s.classes)
        ).to_numpy()  # outputs it was not made for
        off = s.off_classes(imagery)  # too weak to report, or switched off for this camera
        drop |= ((det["model"] == name) & det["class_name"].isin(off)).to_numpy()
    out = det[~drop].copy()
    for name, s in sups.items():
        m = out["model"] == name
        out.loc[m, "class_id"] = out.loc[m, "class_name"].map(ids[s.adds_to]).astype(int)
        out.loc[m, "model"] = s.adds_to
    return out


def drop_wide_boxes(det: pd.DataFrame, max_aspect: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Drop boxes wider than the class allows (``max_aspect``: model role -> class -> width / height)."""
    keep = np.ones(len(det), dtype=bool)
    ratio = (det["x2"] - det["x1"]) / (det["y2"] - det["y1"]).clip(lower=1e-6)
    for role, limits in max_aspect.items():
        for cls, limit in limits.items():
            keep &= ~(
                (det["model"] == role) & (det["class_name"] == cls) & (ratio > limit)
            ).to_numpy()
    return det[keep]


def mask_vehicles(
    det: pd.DataFrame, vehicles: pd.DataFrame, vm: VehicleMask
) -> tuple[pd.DataFrame, int]:
    """Drop detections of the masked models whose box lies mostly inside a vehicle box of the same frame: a
    "pothole" on a lorry's tyre, a "sign" that is a bus's rear triangle. Returns the kept rows and the count."""
    v = vehicles[vehicles["class_name"].isin(vm.classes) & (vehicles["score"] >= vm.conf)]
    if v.empty or det.empty:
        return det, 0
    by_img = {i: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for i, g in v.groupby("image_id")}
    drop = np.zeros(len(det), dtype=bool)
    for k, row in enumerate(det.itertuples(index=False)):
        boxes = by_img.get(row.image_id)
        if boxes is None or row.model not in vm.roles:
            continue
        area = max((row.x2 - row.x1) * (row.y2 - row.y1), 1e-9)
        iw = np.clip(np.minimum(boxes[:, 2], row.x2) - np.maximum(boxes[:, 0], row.x1), 0, None)
        ih = np.clip(np.minimum(boxes[:, 3], row.y2) - np.maximum(boxes[:, 1], row.y1), 0, None)
        drop[k] = bool(((iw * ih) / area >= vm.min_inside).any())
    return det[~drop], int(drop.sum())


def attach_crop_labels(det: pd.DataFrame, raw_crops: pd.DataFrame) -> pd.DataFrame:
    """Crop labels of the kept detections, keyed by ``det_id`` (``crop_labels`` contract)."""
    cols = [c.name for c in columns("crop_labels")]
    if raw_crops.empty or det.empty:
        return pd.DataFrame(columns=cols)
    m = raw_crops.merge(det[["raw_id", "det_id"]], on="raw_id", how="inner")
    m["side"] = None
    return m.sort_values(["det_id", "classifier"]).reset_index(drop=True)[cols]


class Detect(Stage):
    id: ClassVar[str] = "S03"
    name: ClassVar[str] = "detect"
    inputs: ClassVar[tuple[str, ...]] = ("images", "blur_log")
    outputs: ClassVar[tuple[str, ...]] = ("detections", "crop_labels")
    config_sections: ClassVar[tuple[str, ...]] = ("pipeline", "taxonomy", "models", "corridors")

    def extra_cache_key(self, ctx: RunContext) -> str:
        if is_fixture(ctx):
            return fixture_cache_key(("detections.parquet", "crop_labels.parquet"))
        return gpu_cache_key(ctx, FILES)

    def run(self, ctx: RunContext) -> None:
        images = ctx.read("images")
        if is_fixture(ctx):
            known = set(images["image_id"])
            det = read_artefact("detections", fixture_dir())
            crops = read_artefact("crop_labels", fixture_dir())
            ctx.write("detections", det[det["image_id"].isin(known)])
            ctx.write("crop_labels", crops[crops["image_id"].isin(known)])
            return
        skipped = frozenset(gpu_manifest(ctx).get("skipped_roles", []))
        blur = ctx.read("blur_log")
        raw = pd.read_parquet(gpu_file(ctx, "detections_raw.parquet"))
        raw = raw[raw["image_id"].isin(set(blur["image_id"]))]
        roles = detector_roles(ctx.cfg)
        entries = {
            r: ctx.cfg.models.supplements.get(r) or ctx.cfg.models.registry[r] for r in roles
        }  # type: ignore[index]
        missing = [r for r in roles[2:] if r not in skipped and not (raw["model"] == r).any()]
        if (
            missing
        ):  # a configured supplement that did not run would turn its classes into false "absent"
            raise StageError(
                self.id,
                f"the GPU result has no boxes from supplementary detectors {missing}: rerun the GPU job",
            )
        thr = {r: class_thresholds(r, ctx.cfg) for r in roles}
        size = {r: entries[r].imgsz for r in roles}
        modes = {r: entries[r].inference for r in roles}
        det = select_detections(
            raw, thr, size, images[["image_id", "width", "height"]], ctx.corridor.camera, modes
        )
        det = merge_supplements(det, ctx.cfg, ctx.corridor.imagery, skipped)
        det = drop_wide_boxes(det, {r: e.max_aspect for r, e in entries.items() if e.max_aspect})
        vm = ctx.cfg.models.vehicle_mask
        vpath = gpu_dir(ctx) / "vehicles_raw.parquet"
        if vm is not None and vpath.exists():
            det, n_masked = mask_vehicles(det, pd.read_parquet(vpath), vm)
            ctx.log.info("%d boxes dropped as lying on vehicles", n_masked)
        det = det.sort_values(
            ["image_id", "model", "class_id", "score", "x1"],
            ascending=[True, True, True, False, True],
        ).reset_index(drop=True)
        det["det_id"] = [f"det_{k:07d}" for k in range(len(det))]
        crops_path = gpu_file(ctx, "detections_raw.parquet").with_name("crop_labels_raw.parquet")
        raw_crops = pd.read_parquet(crops_path) if crops_path.exists() else pd.DataFrame()
        crops = attach_crop_labels(det, raw_crops)
        ctx.log.info(
            "%d detections kept of %d raw boxes: %s",
            len(det),
            len(raw),
            det["class_name"].value_counts().to_dict(),
        )
        ctx.write("detections", det.drop(columns=["raw_id"]))
        ctx.write("crop_labels", crops)
