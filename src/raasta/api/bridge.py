"""Bridge-crack triage demo (surrogate model): upload one photo, get the cracks marked and a share of the surface.

The serving process runs no model: the photo goes to ``python -m raasta.models.bridge_crack`` as a separate
process, as video uploads do. Photos are processed in a temporary folder and deleted; nothing is kept.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from slowapi import Limiter

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_BYTES = 12 << 20
TIMEOUT_S = 90
RATE = "20/minute"
WEIGHTS = "bridge_crack.onnx"


def add_bridge_routes(app: FastAPI, data_dir: Path, limiter: Limiter) -> None:
    weights = data_dir / "weights" / WEIGHTS

    @app.get("/bridge/config")
    def bridge_config() -> dict[str, Any]:
        return {
            "available": weights.is_file(),
            "max_mb": MAX_BYTES >> 20,
            "note": "Surrogate model trained on a small public bridge-crack set; visible cracking only.",
        }

    @app.post("/bridge/analyse")
    @limiter.limit(RATE)
    async def analyse(request: Request, photo: Annotated[UploadFile, File()]) -> dict[str, Any]:
        if not weights.is_file():
            raise HTTPException(
                status_code=503, detail="the bridge-crack model is not installed on this server"
            )
        ext = Path(photo.filename or "").suffix.lower()
        if ext not in IMAGE_EXT:
            raise HTTPException(
                status_code=400, detail=f"the photo must be one of {sorted(IMAGE_EXT)}"
            )
        data = await photo.read(MAX_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="empty file")
        if len(data) > MAX_BYTES:
            raise HTTPException(status_code=413, detail=f"photo larger than {MAX_BYTES >> 20} MB")
        with tempfile.TemporaryDirectory(prefix="raasta-bridge-") as tmp:
            src, out = Path(tmp) / f"in{ext}", Path(tmp) / "overlay.png"
            src.write_bytes(data)
            try:
                done = subprocess.run(
                    [sys.executable, "-m", "raasta.models.bridge_crack", str(src), str(out), str(weights)],
                    capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
                )  # fmt: skip
            except subprocess.TimeoutExpired as exc:
                raise HTTPException(status_code=504, detail="the analysis took too long") from exc
            if done.returncode != 0 or not out.is_file():
                raise HTTPException(
                    status_code=422, detail="the photo could not be analysed (is it an image?)"
                )
            result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
            result["overlay_png_base64"] = base64.b64encode(out.read_bytes()).decode("ascii")
        return result
