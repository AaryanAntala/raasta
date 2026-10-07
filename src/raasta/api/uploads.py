"""Video uploads (ADR-018): the API stores the files and starts ``raasta video add`` as a separate process.

The serving process never decodes video or runs a model (``tests/unit/test_no_detector_imports.py``); it only
streams the upload to disk with a size cap, starts the worker and reads the worker's JSON status file. One video
is processed at a time. Client file names are never used as paths. Uploads are off unless the server is started
on by default; the hosted image turns them off (``RAASTA_ENV=hosted``, or ``RAASTA_ALLOW_UPLOADS=0``), because an open demo must not accept arbitrary large files.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
TRACK_EXT = {".gpx", ".csv"}
CHUNK = 1 << 20
MAX_TRACK_BYTES = 50 << 20
JOB_ID = re.compile(r"^[0-9a-f]{32}$")


def _ext(name: str | None, allowed: set[str], what: str) -> str:
    ext = Path(name or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"the {what} must be one of {sorted(allowed)}")
    return ext


async def _save(upload: UploadFile, dst: Path, limit: int) -> int:
    size = 0
    with dst.open("wb") as f:
        while chunk := await upload.read(CHUNK):
            size += len(chunk)
            if size > limit:
                f.close()
                dst.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"file larger than {limit >> 20} MB")
            f.write(chunk)
    if size == 0:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="empty file")
    return size


def add_upload_routes(
    app: FastAPI,
    data_dir: Path,
    *,
    allowed: bool,
    max_video_bytes: int,
    on_done: Callable[[str], None],
    config_dir: Path | None = None,
) -> None:
    root = data_dir / "uploads"
    procs: dict[str, subprocess.Popen[bytes]] = {}

    def job_dir(job_id: str) -> Path:
        if not JOB_ID.match(job_id):
            raise HTTPException(status_code=404, detail="no such upload")
        d = root / job_id
        if not (d / "job.json").exists():
            raise HTTPException(status_code=404, detail="no such upload")
        return d

    def status(job_id: str) -> dict[str, Any]:
        d = job_dir(job_id)
        job = json.loads((d / "job.json").read_text())
        st_file = d / "status.json"
        st: dict[str, Any] = (
            json.loads(st_file.read_text())
            if st_file.exists()
            else {"state": "queued", "steps": {}}
        )
        p = procs.get(job_id)
        if st.get("state") == "running" and (p is None or p.poll() is not None):
            # the worker ended (or the server restarted) without writing a final state
            st = {
                **st,
                "state": "failed",
                "error": "the processing stopped unexpectedly; please try again",
            }
        if st.get("state") == "done" and not job.get("registered"):
            on_done(st["corridor_id"])
            job["registered"] = True
            (d / "job.json").write_text(json.dumps(job))
        return {"id": job_id, "name": job["name"], "created": job["created"], **st}

    def busy() -> bool:
        return any(p.poll() is None for p in procs.values())

    @app.get("/uploads/config")
    def upload_config() -> dict[str, Any]:
        return {"allowed": allowed, "max_video_mb": max_video_bytes >> 20,
                "video_types": sorted(VIDEO_EXT), "track_types": sorted(TRACK_EXT)}  # fmt: skip

    @app.get("/uploads")
    def list_uploads() -> list[dict[str, Any]]:
        if not root.is_dir():
            return []
        jobs = [
            status(d.name)
            for d in root.iterdir()
            if JOB_ID.match(d.name) and (d / "job.json").exists()
        ]
        return sorted(jobs, key=lambda j: -float(j["created"]))

    @app.get("/uploads/{job_id}")
    def get_upload(job_id: str) -> dict[str, Any]:
        return status(job_id)

    @app.post("/uploads", status_code=202)
    async def post_upload(
        video: Annotated[UploadFile, File()],
        track: Annotated[UploadFile, File()],
        name: Annotated[str, Form(min_length=3, max_length=80)],
        road_ref: Annotated[str, Form(max_length=40)] = "",
        hfov_deg: Annotated[float, Form(ge=30.0, le=170.0)] = 90.0,
        offset_s: Annotated[float, Form(ge=-86400.0, le=86400.0)] = 0.0,
        bonnet_frac: Annotated[float, Form(ge=0.0, le=0.4)] = 0.0,
    ) -> dict[str, Any]:
        if not allowed:
            raise HTTPException(status_code=403, detail="uploads are switched off on this server")
        if busy():
            raise HTTPException(
                status_code=409, detail="another video is being processed; try again when it ends"
            )
        if road_ref and not re.fullmatch(r"[A-Za-z0-9 \-/]+", road_ref):
            raise HTTPException(
                status_code=400,
                detail="road reference may contain letters, digits, spaces, - and /",
            )
        vext = _ext(video.filename, VIDEO_EXT, "video")
        text = _ext(track.filename, TRACK_EXT, "GPS track")
        job_id = uuid.uuid4().hex
        d = root / job_id
        d.mkdir(parents=True)
        try:
            await _save(video, d / f"video{vext}", max_video_bytes)
            await _save(track, d / f"track{text}", MAX_TRACK_BYTES)
        except HTTPException:
            for f in d.iterdir():
                f.unlink()
            d.rmdir()
            raise
        cid = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "corridor"
        cid = f"{cid}_{job_id[:6]}"
        (d / "job.json").write_text(
            json.dumps({"name": name, "corridor_id": cid, "created": time.time()})
        )
        cmd = [
            sys.executable, "-m", "raasta.cli", "video", "add",
            "--video", str(d / f"video{vext}"), "--track", str(d / f"track{text}"),
            "--name", name, "--id", cid, "--hfov", str(hfov_deg), "--offset", str(offset_s),
            "--bonnet", str(bonnet_frac), "--status-file", str(d / "status.json"), "--delete-inputs",
            "--data-dir", str(data_dir),
        ]  # fmt: skip
        if road_ref:
            cmd += ["--ref", road_ref]
        if config_dir is not None:
            cmd += ["--config-dir", str(config_dir)]
        with (d / "worker.log").open("wb") as log:
            procs[job_id] = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ}
            )
        return {"id": job_id, "corridor_id": cid, "state": "queued"}
