"""Routes for works verification, bridge monitoring and tunnel lighting on the visitor's own inputs.

- ``POST /verify``: two analysed roads (corridors) and either the earlier survey's planned works or an uploaded claims
  CSV. Runs in the serving process (tables only, no model). Each work comes with its place on the map.
- ``POST /monitor/analyse``: a CSV of sensor readings, one row per event (``raasta.shm.upload``). No model.
- ``POST /tunnel/photo``: one photo; ``POST /tunnel/video`` (then ``GET /tunnel/jobs/{id}``): a drive through a tunnel.
  The lamp detector runs in a separate process (``python -m raasta.models.tunnel_lamps``), as video uploads and the
  bridge-crack demo do, so the serving process imports no model library. One video is processed at a time; the last
  ``KEEP_JOBS`` jobs are kept (frames and results, never the video).

Uploaded files go to a temporary or job folder; client file names are never used as paths.
"""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from slowapi import Limiter

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
MAX_PHOTO_BYTES = 25 << 20
MAX_VIDEO_BYTES = 1024 << 20
MAX_CSV_BYTES = 20 << 20
PHOTO_TIMEOUT_S = 180
KEEP_JOBS = 10
LAMP_WEIGHTS = Path("lamps") / "lamps_rfdetr_s.onnx"
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
CHUNK = 1 << 20


async def _read(upload: UploadFile, limit: int, allowed: set[str], what: str) -> tuple[bytes, str]:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"the {what} must be one of {sorted(allowed)}")
    data = await upload.read(limit + 1)
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"{what} larger than {limit >> 20} MB")
    return data, ext


async def _save(upload: UploadFile, dst: Path, limit: int) -> None:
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


def add_feature_routes(
    app: FastAPI,
    data_dir: Path,
    limiter: Limiter,
    run_dir_of: Callable[[str], Path],
    config_dir: Path | None = None,
) -> None:
    weights = data_dir / "weights" / LAMP_WEIGHTS
    jobs_root = data_dir / "tunnel_jobs"
    procs: dict[str, subprocess.Popen[bytes]] = {}

    # -- works verification ------------------------------------------------------------------------
    @app.post("/verify")
    @limiter.limit("10/minute")
    async def verify(
        request: Request,
        before: Annotated[str, Form(max_length=80)],
        after: Annotated[str, Form(max_length=80)],
        works: Annotated[str, Form(pattern="^(plan|all|claims)$")] = "all",
        plan_id: Annotated[str, Form(max_length=80)] = "",
        scenario: Annotated[str, Form(pattern="^(standard|pre_monsoon)$")] = "standard",
        chainage_offset_m: Annotated[float, Form(ge=-1e7, le=1e7)] = 0.0,
        claims_on_after: Annotated[bool, Form()] = False,
        compare_across_cameras: Annotated[bool, Form()] = False,
        claims: Annotated[UploadFile | None, File()] = None,
    ) -> dict[str, Any]:
        import numpy as np
        import pandas as pd

        from raasta.core.config import default_config_dir, load_config
        from raasta.verify.check import verify_works
        from raasta.verify.config import VerifyConfig
        from raasta.verify.report import _plain, records
        from raasta.verify.survey import load_survey
        from raasta.verify.works import works_from_claims, works_from_interventions, works_from_plan

        corridors = data_dir / "corridors"
        cfg = load_config(
            config_dir or default_config_dir(), corridors if corridors.is_dir() else None
        )
        vcfg = VerifyConfig.from_config(cfg, compare_across_cameras=compare_across_cameras)
        try:
            a, b = run_dir_of(before), run_dir_of(after)
        except Exception as exc:
            raise HTTPException(
                status_code=404, detail=f"no analysed road called {before!r} or {after!r}"
            ) from exc
        ref, later = load_survey(a, cfg), load_survey(b, cfg)  # two objects, even for one road
        try:
            if works == "plan":
                w = works_from_plan(ref, plan_id, vcfg)
            elif works == "all":
                w = works_from_interventions(ref, None, scenario, vcfg)
            else:
                if claims is None:
                    raise HTTPException(status_code=400, detail="upload the claims CSV")
                data, _ = await _read(claims, MAX_CSV_BYTES, {".csv"}, "claims file")
                table = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
                reference = later if claims_on_after else ref
                w = works_from_claims(table, reference, vcfg, chainage_offset_m=chainage_offset_m)
                ref = reference
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc).strip("'\"")) from exc
        result = verify_works(w, ref, later, vcfg)
        rows = records(result.table)
        # each work's place on the map: the middle of its stretch on the reference survey's road
        mid = []
        for r in rows:
            a_ch, b_ch = r.get("ref_ch_from_m"), r.get("ref_ch_to_m")
            ends = [float(v) for v in (a_ch, b_ch) if v is not None]
            mid.append(sum(ends) / len(ends) if ends else 0.0)
        if rows:
            ll = ref.lonlat_at(np.asarray(mid, dtype=float))
            for r, (lon, lat) in zip(rows, ll, strict=True):
                r["lon"], r["lat"] = round(float(lon), 6), round(float(lat), 6)
        line = np.asarray(ref.centreline.geometry.iloc[0].coords, dtype=float)
        step = max(1, len(line) // 1500)
        return {"before": before, "after": after, "reference": ref.name, "summary": _plain(result.summary),
                "warnings": list(result.warnings), "works": rows,
                "line": [[round(x, 6), round(y, 6)] for x, y in line[::step, :2]]}  # fmt: skip

    # -- bridge monitoring -------------------------------------------------------------------------
    @app.post("/monitor/analyse")
    @limiter.limit("20/minute")
    async def monitor(
        request: Request,
        table: Annotated[UploadFile, File()],
        healthy_events: Annotated[int, Form(ge=0, le=100_000)] = 0,
        healthy_rows: Annotated[str, Form(pattern=r"^(\d+:\d+)?$")] = "",
        healthy_from: Annotated[str, Form(max_length=40)] = "",
        healthy_to: Annotated[str, Form(max_length=40)] = "",
    ) -> dict[str, Any]:
        from raasta.shm.upload import TableError, analyse

        data, _ = await _read(table, MAX_CSV_BYTES, {".csv"}, "sensor table")
        rows = (
            (int(healthy_rows.split(":")[0]), int(healthy_rows.split(":")[1]))
            if healthy_rows
            else None
        )
        dates = (healthy_from, healthy_to) if healthy_from or healthy_to else None
        try:
            return analyse(data, healthy_events or None, rows, dates)
        except TableError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -- tunnel lighting ---------------------------------------------------------------------------
    def running(job_id: str) -> bool:
        p = procs.get(job_id)
        return p is not None and p.poll() is None

    def busy() -> bool:
        return any(running(j) for j in procs)

    @app.get("/tunnel/config")
    def tunnel_config() -> dict[str, Any]:
        return {"available": weights.is_file(), "max_photo_mb": MAX_PHOTO_BYTES >> 20,
                "max_video_mb": MAX_VIDEO_BYTES >> 20, "busy": busy()}  # fmt: skip

    def need_weights() -> None:
        if not weights.is_file():
            raise HTTPException(
                status_code=503, detail="the tunnel lamp model is not installed on this server"
            )

    @app.post("/tunnel/photo")
    @limiter.limit("20/minute")
    async def tunnel_photo(
        request: Request,
        photo: Annotated[UploadFile, File()],
        hfov_deg: Annotated[float, Form(ge=30.0, le=170.0)] = 90.0,
    ) -> dict[str, Any]:
        need_weights()
        data, ext = await _read(photo, MAX_PHOTO_BYTES, IMAGE_EXT, "photo")
        with tempfile.TemporaryDirectory(prefix="raasta-tunnel-") as tmp:
            src, out = Path(tmp) / f"in{ext}", Path(tmp) / "out"
            src.write_bytes(data)
            try:
                done = subprocess.run(
                    [sys.executable, "-m", "raasta.models.tunnel_lamps", "photo", str(src), str(out), str(weights),
                     "--hfov", str(hfov_deg)],
                    capture_output=True, text=True, timeout=PHOTO_TIMEOUT_S, check=False,
                )  # fmt: skip
            except subprocess.TimeoutExpired as exc:
                raise HTTPException(status_code=504, detail="the analysis took too long") from exc
            if done.returncode != 0 or not (out / "result.json").is_file():
                raise HTTPException(
                    status_code=422, detail="the photo could not be analysed (is it an image?)"
                )
            result: dict[str, Any] = json.loads((out / "result.json").read_text(encoding="utf-8"))
            result["image_jpg_base64"] = base64.b64encode((out / "image.jpg").read_bytes()).decode(
                "ascii"
            )
        return result

    def tidy() -> None:
        """Keep the newest ``KEEP_JOBS`` jobs that are not running."""
        if not jobs_root.is_dir():
            return
        old = [
            d
            for d in jobs_root.iterdir()
            if d.is_dir() and (d / "job.json").is_file() and not running(d.name)
        ]
        for d in sorted(old, key=lambda d: d.stat().st_mtime, reverse=True)[KEEP_JOBS:]:
            shutil.rmtree(d, ignore_errors=True)

    @app.post("/tunnel/video", status_code=202)
    @limiter.limit("6/minute")
    async def tunnel_video(
        request: Request,
        video: Annotated[UploadFile, File()],
        speed_kmh: Annotated[float, Form(ge=5.0, le=150.0)] = 60.0,
        hfov_deg: Annotated[float, Form(ge=30.0, le=170.0)] = 90.0,
    ) -> dict[str, Any]:
        need_weights()
        if busy():
            raise HTTPException(
                status_code=409,
                detail="another tunnel video is being analysed; try again when it ends",
            )
        ext = Path(video.filename or "").suffix.lower()
        if ext not in VIDEO_EXT:
            raise HTTPException(
                status_code=400, detail=f"the video must be one of {sorted(VIDEO_EXT)}"
            )
        tidy()
        job_id = uuid.uuid4().hex
        d = jobs_root / job_id
        d.mkdir(parents=True)
        try:
            await _save(video, d / f"video{ext}", MAX_VIDEO_BYTES)
        except HTTPException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        name = re.sub(r"[^\w .-]", "", Path(video.filename or "video").name)[:80]
        (d / "job.json").write_text(json.dumps({"created": time.time(), "speed_kmh": speed_kmh, "hfov_deg": hfov_deg,
                                                "name": name}), encoding="utf-8")  # fmt: skip
        cmd = [sys.executable, "-m", "raasta.models.tunnel_lamps", "video", str(d / f"video{ext}"), str(d / "out"),
               str(weights), "--speed-kmh", str(speed_kmh), "--hfov", str(hfov_deg), "--status", str(d / "status.json")]  # fmt: skip
        with (d / "worker.log").open("wb") as log:
            procs[job_id] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        return {"id": job_id, "state": "queued"}

    def job_dir(job_id: str) -> Path:
        d = jobs_root / job_id
        if not JOB_ID.match(job_id) or not (d / "job.json").is_file():
            raise HTTPException(status_code=404, detail="no such tunnel job")
        return d

    def job_state(job_id: str, with_result: bool) -> dict[str, Any]:
        d = job_dir(job_id)
        job = json.loads((d / "job.json").read_text(encoding="utf-8"))
        st_file = d / "status.json"
        st: dict[str, Any] = (
            json.loads(st_file.read_text(encoding="utf-8"))
            if st_file.is_file()
            else {"state": "queued"}
        )
        if job.get("cancelled"):
            st = {"state": "cancelled"}
        elif st.get("state") in ("queued", "running") and not running(job_id):
            st = {"state": "failed", "error": "the analysis stopped unexpectedly; please try again"}
        if st.get("state") in ("done", "failed", "cancelled"):
            for v in d.glob("video.*"):
                v.unlink(missing_ok=True)  # the video is not kept once analysed
        if st.get("state") == "done" and with_result:
            res = d / "out" / "result.json"
            st["result"] = json.loads(res.read_text(encoding="utf-8")) if res.is_file() else None
        return {"id": job_id, "name": job.get("name", ""), "created": job.get("created"),
                "speed_kmh": job.get("speed_kmh"), **st}  # fmt: skip

    @app.get("/tunnel/jobs")
    def tunnel_jobs(ids: str = "") -> list[dict[str, Any]]:
        """The jobs named in ``ids`` (comma-separated) that still exist: a browser lists only the videos it sent,
        never other visitors'."""
        wanted = [i for i in ids.split(",")[:20] if JOB_ID.match(i)]
        ids_ok = [i for i in wanted if (jobs_root / i / "job.json").is_file()]
        return sorted(
            (job_state(i, False) for i in ids_ok), key=lambda j: -float(j.get("created") or 0)
        )

    @app.get("/tunnel/jobs/{job_id}")
    def tunnel_job(job_id: str) -> dict[str, Any]:
        return job_state(job_id, True)

    @app.post("/tunnel/jobs/{job_id}/cancel")
    def tunnel_cancel(job_id: str) -> dict[str, Any]:
        d = job_dir(job_id)
        if running(job_id):
            procs[job_id].terminate()
        job = json.loads((d / "job.json").read_text(encoding="utf-8"))
        job["cancelled"] = True
        (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
        return job_state(job_id, False)

    @app.get("/tunnel/jobs/{job_id}/frames/{name}")
    def tunnel_frame(job_id: str, name: str) -> Any:
        from fastapi.responses import FileResponse

        if not re.fullmatch(r"frame_f\d{4}\.jpg", name):
            raise HTTPException(status_code=404, detail="no such frame")
        f = job_dir(job_id) / "out" / name
        if not f.is_file():
            raise HTTPException(status_code=404, detail="no such frame")
        return FileResponse(f, media_type="image/jpeg")
