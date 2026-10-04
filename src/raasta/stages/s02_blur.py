"""S02 privacy blur (PLAN §8.3; task B5).

Real mode applies the face and licence-plate boxes found on the GPU (EgoBlur Gen2 once its weights are in place)
to the raw frames and writes the copies that are the only images ever served (``images_blurred/``). Mapillary
blurs faces and plates in its own pipeline before publishing; until the second blur runs, the log says
``mapillary_source_only`` so nobody mistakes the source blur for ours.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pandas as pd

from raasta.core.contracts import columns
from raasta.core.stage import RunContext, Stage
from raasta.stages._fixture_source import is_fixture
from raasta.stages._gpu_source import gpu_cache_key, gpu_file, gpu_manifest

FILES = ("privacy_boxes.parquet", "job_manifest.json")
SERVED_JPEG_QUALITY = 85  # evidence images; keeps the hosted copy of a 25 km run near 0.5 GB


def blur_frames(
    kept: pd.DataFrame, boxes: pd.DataFrame, out_dir: Path
) -> list[tuple[str, int, int, str]]:
    import cv2

    from raasta.models.batch_job import blur_boxes

    by_image = {i: g for i, g in boxes.groupby("image_id")} if len(boxes) else {}
    rows = []
    for r in kept.itertuples(index=False):
        img = cv2.imread(r.local_path)
        if img is None:
            raise OSError(f"cannot read {r.local_path}")
        g = by_image.get(r.image_id)
        if g is not None:
            img = blur_boxes(
                img, list(g[["x1", "y1", "x2", "y2"]].itertuples(index=False, name=None))
            )
        target = out_dir / f"{r.image_id}.jpg"
        cv2.imwrite(str(target), img, [cv2.IMWRITE_JPEG_QUALITY, SERVED_JPEG_QUALITY])
        rel = target.relative_to(
            out_dir.parent.parent
        )  # relative to the run folder, so a copied run still works
        faces = 0 if g is None else int((g["kind"] == "face").sum())
        plates = 0 if g is None else int((g["kind"] == "plate").sum())
        rows.append((r.image_id, faces, plates, rel.as_posix()))
    return rows


class Blur(Stage):
    id: ClassVar[str] = "S02"
    name: ClassVar[str] = "blur"
    inputs: ClassVar[tuple[str, ...]] = ("images", "images_qc")
    outputs: ClassVar[tuple[str, ...]] = ("blur_log",)
    extra_outputs: ClassVar[tuple[str, ...]] = ("images_blurred",)
    config_sections: ClassVar[tuple[str, ...]] = ("models",)
    code_modules: ClassVar[tuple[str, ...]] = ("raasta.models.batch_job",)

    def extra_cache_key(self, ctx: RunContext) -> str:
        return "" if is_fixture(ctx) else gpu_cache_key(ctx, FILES)

    def run(self, ctx: RunContext) -> None:
        images, qc = ctx.read("images"), ctx.read("images_qc")
        kept = images[images["image_id"].isin(qc.loc[qc["keep"], "image_id"])]
        cols = [c.name for c in columns("blur_log")]
        if is_fixture(ctx):  # synthetic frames show no people or vehicles
            rows = [(i, 0, 0, p) for i, p in zip(kept["image_id"], kept["local_path"], strict=True)]
            ctx.write("blur_log", pd.DataFrame([(*r, "fixture") for r in rows], columns=cols))
            return
        manifest = gpu_manifest(ctx)
        boxes = pd.read_parquet(gpu_file(ctx, "privacy_boxes.parquet"))
        rows = blur_frames(kept, boxes, ctx.extra_dir("images_blurred"))
        engine = manifest.get("privacy_engine", "unknown")
        if engine == "mapillary_source_only":
            ctx.log.warning("no second blur ran: the served images carry Mapillary's own blur only")
        ctx.write("blur_log", pd.DataFrame([(*r, engine) for r in rows], columns=cols))
