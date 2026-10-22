"""The Raasta API (PLAN §8.11; tasks E2, E3).

Read-mostly endpoints over one finished run per corridor (``db.repo.FileRepo``), a live budget plan, reviews and a
hash-chained audit log per browser session. Every response goes through ``public``, which removes internal
provenance keys (``status``, ``rule_status``, ``licence_tier``, ``source``) at any depth; the optimiser's own result
status is served as ``outcome``. Only blurred images are served.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import orjson
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from raasta import __version__
from raasta.api.audit import SessionStore
from raasta.api.bridge import add_bridge_routes
from raasta.api.features import add_feature_routes
from raasta.api.uploads import add_upload_routes
from raasta.core.config import Config
from raasta.db.repo import INTERNAL_KEYS, FileRepo, NotFoundError, plain
from raasta.optimise.mckp import solve
from raasta.stages.s15_plans import plan_json

SESSION_COOKIE = "raasta_session"
PLAN_RATE = "30/minute"
MAX_STRIP_M = 5000.0  # one request renders at most five 1 km sheets
MAX_BUDGET_INR = 10**11  # 10,000 crore: far above any corridor programme, rejects nonsense input


def public(v: Any) -> Any:
    """``v`` without internal provenance keys, at any depth."""
    if isinstance(v, dict):
        return {k: public(x) for k, x in v.items() if k not in INTERNAL_KEYS}
    if isinstance(v, list):
        return [public(x) for x in v]
    return v


class PublicJSON(JSONResponse):
    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return orjson.dumps(public(plain(content)), option=orjson.OPT_NON_STR_KEYS)


# --------------------------------------------------------------------------------------------
# request bodies
# --------------------------------------------------------------------------------------------
class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    budget_inr: int = Field(ge=0, le=MAX_BUDGET_INR)
    lambda_safety: float = Field(default=1.0, ge=0.0, le=10.0)
    scenario: Literal["standard", "pre_monsoon"] = "standard"
    must_do_policy: bool = True


class SignoffRequest(PlanRequest):
    engineer_name: str = Field(min_length=1, max_length=80)
    designation: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=2000)


REVIEWABLE = ("missing", "damaged", "faded", "obscured")


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_type: Literal["finding", "plan_item", "segment"]
    item_id: str = Field(min_length=1, max_length=64)
    decision: Literal["accept", "reject", "correct"]
    reviewer_name: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=2000)
    correction: dict[str, Any] | None = None


# --------------------------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------------------------
def create_app(
    data_dir: Path,
    cfg: Config,
    corridors: list[str] | None = None,
    *,
    metrics_dir: Path | None = None,
    cors_origins: list[str] | None = None,
    hosted: bool = False,
    static_dir: Path | None = None,
    allow_uploads: bool = False,
    max_upload_mb: int = 2048,
    config_dir: Path | None = None,
) -> FastAPI:
    """``corridors``: ids to serve (default: every configured corridor with a run in ``data_dir``)."""
    wanted = corridors if corridors is not None else sorted(cfg.corridors)
    repos: dict[str, FileRepo] = {}
    for cid in wanted:
        try:
            repos[cid] = FileRepo.latest(data_dir, cfg, cid)
        except NotFoundError:
            if corridors is not None:
                raise
    sessions = SessionStore()
    limiter = Limiter(key_func=get_remote_address)

    app = FastAPI(title="Raasta API", version=__version__, default_response_class=PublicJSON)
    app.state.limiter = limiter
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(NotFoundError)
    async def _not_found(request: Request, exc: NotFoundError) -> PublicJSON:
        return PublicJSON({"detail": f"not found: {exc}"}, status_code=404)

    @app.exception_handler(RateLimitExceeded)
    async def _rate(request: Request, exc: RateLimitExceeded) -> PublicJSON:
        return PublicJSON({"detail": f"too many requests: {exc.detail}"}, status_code=429)

    def repo(corridor_id: str) -> FileRepo:
        r = repos.get(corridor_id)
        if r is None:
            raise NotFoundError(f"corridor {corridor_id}")
        return r

    def session_id(request: Request, response: Response) -> str:
        sid = request.cookies.get(SESSION_COOKIE)
        if not sid or len(sid) > 64:
            sid = sessions.new_id()
            response.set_cookie(SESSION_COOKIE, sid, httponly=True, samesite="lax", secure=hosted)
        return sid

    # -- read endpoints --------------------------------------------------------------------------
    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "corridors": sorted(repos)}

    @app.get("/corridors")
    def list_corridors() -> list[dict[str, Any]]:
        return [
            {k: v for k, v in r.corridor().items() if k != "geometry"}
            for _, r in sorted(repos.items())
        ]

    @app.get("/corridors/{corridor_id}")
    def get_corridor(corridor_id: str) -> dict[str, Any]:
        return repo(corridor_id).corridor()

    @app.get("/corridors/{corridor_id}/segments")
    def get_segments(corridor_id: str) -> dict[str, Any]:
        return repo(corridor_id).segments_geojson()

    @app.get("/corridors/{corridor_id}/segments/{segment_id}")
    def get_segment(corridor_id: str, segment_id: str) -> dict[str, Any]:
        return repo(corridor_id).segment(segment_id)

    @app.get("/corridors/{corridor_id}/findings")
    def get_findings(
        corridor_id: str,
        type: str | None = Query(default=None, max_length=32),
        criticality: str | None = Query(default=None, max_length=16),
    ) -> list[dict[str, Any]]:
        return repo(corridor_id).findings(type, criticality)

    @app.get("/corridors/{corridor_id}/findings/{finding_id}")
    def get_finding(corridor_id: str, finding_id: str) -> dict[str, Any]:
        return repo(corridor_id).finding(finding_id)

    @app.get("/corridors/{corridor_id}/at-risk")
    def get_at_risk(
        corridor_id: str, limit: int = Query(default=50, ge=1, le=500)
    ) -> list[dict[str, Any]]:
        return repo(corridor_id).at_risk(limit)

    @app.get("/corridors/{corridor_id}/frontier")
    def get_frontier(
        corridor_id: str, scenario: Literal["standard", "pre_monsoon"] = "standard"
    ) -> list[dict[str, Any]]:
        return repo(corridor_id).frontier(scenario)

    @app.get("/corridors/{corridor_id}/plans")
    def get_plans(corridor_id: str) -> list[dict[str, Any]]:
        return repo(corridor_id).plans()

    @app.get("/corridors/{corridor_id}/plans/{plan_id}")
    def get_plan(corridor_id: str, plan_id: str) -> dict[str, Any]:
        return repo(corridor_id).plan(plan_id)

    @app.get("/corridors/{corridor_id}/works")
    def get_works(
        corridor_id: str, scenario: Literal["standard", "pre_monsoon"] = "standard"
    ) -> list[dict[str, Any]]:
        return repo(corridor_id).works(scenario)

    @app.get("/corridors/{corridor_id}/sensitivity")
    def get_sensitivity(
        corridor_id: str, scenario: Literal["standard", "pre_monsoon"] = "standard"
    ) -> list[dict[str, Any]]:
        return repo(corridor_id).sensitivity(scenario)

    @app.get("/corridors/{corridor_id}/monsoon")
    def get_monsoon(corridor_id: str) -> dict[str, Any]:
        return repo(corridor_id).monsoon()

    @app.get("/corridors/{corridor_id}/resurvey")
    def get_resurvey(corridor_id: str) -> list[dict[str, Any]]:
        return repo(corridor_id).resurvey()

    @app.get("/corridors/{corridor_id}/images/{image_id}", response_class=FileResponse)
    def get_image(corridor_id: str, image_id: str) -> FileResponse:
        return FileResponse(repo(corridor_id).image_path(image_id), media_type="image/jpeg")

    @app.get("/corridors/{corridor_id}/images/{image_id}/detections")
    def get_image_detections(corridor_id: str, image_id: str) -> dict[str, Any]:
        return repo(corridor_id).image_detections(image_id)

    @app.get("/eval/summary")
    def eval_summary() -> dict[str, Any]:
        out: dict[str, Any] = {
            "note": "Public-benchmark numbers; field numbers are reported separately.",
            "models": {},
        }
        for f in sorted((metrics_dir or Path("metrics")).glob("*_public.json")):
            doc = json.loads(f.read_text())
            runs = doc.get("runs") or {"run": doc.get("run")}
            out["models"][doc.get("model", f.stem)] = {
                "note": doc.get("note"),
                "runs": {
                    name: {"test": r.get("test"), "val": r.get("val")}
                    for name, r in runs.items()
                    if r
                },
            }
        night = (metrics_dir or Path("metrics")) / "night_pass.json"
        if (
            night.exists()
        ):  # relative sign brightness on the night drive, not a retroreflectivity measurement
            out["night"] = json.loads(night.read_text())
        for key, name in (
            ("field", "field_audit.json"),
            ("field_human", "field_audit_human.json"),
            ("findings_human", "field_findings.json"),
        ):
            f = (metrics_dir or Path("metrics")) / name
            if (
                f.exists()
            ):  # field numbers per corridor, kept apart from the public-benchmark numbers
                out[key] = json.loads(f.read_text())
        return out

    @app.get("/corridors/{corridor_id}/changes")
    def get_changes(corridor_id: str, against: str = Query(max_length=64)) -> dict[str, Any]:
        """Change between two surveys of the same road: the older survey is the earlier one."""
        from raasta.reporting.change import compare

        a, b = repo(corridor_id), repo(against)
        when_a = a.corridor()["imagery"].get("first_capture") or ""
        when_b = b.corridor()["imagery"].get("first_capture") or ""
        older, newer = (a, b) if when_a <= when_b else (b, a)
        out = compare(older, newer)
        if out["summary"]["segments_compared"] == 0:
            raise HTTPException(status_code=404, detail="the two surveys do not overlap")
        return out

    # -- strip chart and exports ------------------------------------------------------------------
    @app.get("/corridors/{corridor_id}/strip", response_class=Response)
    def get_strip(
        corridor_id: str,
        from_m: float = Query(default=0.0, ge=0.0),
        to_m: float = Query(default=1000.0, gt=0.0),
        plan_id: str | None = Query(default=None, max_length=64),
    ) -> Response:
        from raasta.reporting.strip import render_strip

        if to_m - from_m > MAX_STRIP_M:
            raise HTTPException(
                status_code=422, detail=f"at most {MAX_STRIP_M:g} m per strip request"
            )
        r = repo(corridor_id)
        plan = r.plan(plan_id) if plan_id else None
        try:
            svg = render_strip(r, from_m, to_m, plan)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return Response(svg, media_type="image/svg+xml")

    def _csv(text: str, name: str) -> Response:
        return Response(
            text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/corridors/{corridor_id}/export/findings.csv", response_class=Response)
    def export_findings(corridor_id: str) -> Response:
        from raasta.reporting.exports import findings_csv

        return _csv(findings_csv(repo(corridor_id)), f"{corridor_id}_findings.csv")

    @app.get("/corridors/{corridor_id}/register")
    def get_register(
        corridor_id: str,
        kind: str | None = Query(default=None, pattern="^(distress|asset)$"),
        cls: str | None = Query(default=None, max_length=40),
    ) -> list[dict[str, Any]]:
        """Every distress and asset the detectors found on the road, by chainage (the register)."""
        rows = repo(corridor_id).register()
        return [
            r
            for r in rows
            if (kind is None or r["kind"] == kind) and (cls is None or r["class_name"] == cls)
        ]

    @app.get("/corridors/{corridor_id}/export/register.csv", response_class=Response)
    def export_register(corridor_id: str) -> Response:
        from raasta.reporting.exports import register_csv

        return _csv(register_csv(repo(corridor_id)), f"{corridor_id}_register.csv")

    @app.get("/corridors/{corridor_id}/sections")
    def get_sections(corridor_id: str, block_km: float = 5.0) -> list[dict[str, Any]]:
        from raasta.reporting.sections import sections

        return sections(repo(corridor_id), max(0.5, block_km) * 1000.0)

    @app.get("/corridors/{corridor_id}/export/sections.csv", response_class=Response)
    def export_sections(corridor_id: str, block_km: float = 5.0) -> Response:
        from raasta.reporting.exports import sections_csv

        return _csv(
            sections_csv(repo(corridor_id), max(0.5, block_km) * 1000.0),
            f"{corridor_id}_sections.csv",
        )

    @app.get("/corridors/{corridor_id}/export/segments.csv", response_class=Response)
    def export_segments(corridor_id: str) -> Response:
        from raasta.reporting.exports import segments_csv

        return _csv(segments_csv(repo(corridor_id)), f"{corridor_id}_segments.csv")

    @app.get("/corridors/{corridor_id}/plans/{plan_id}/work_orders.csv", response_class=Response)
    def export_work_orders(
        corridor_id: str, plan_id: str, sid: str = Depends(session_id)
    ) -> Response:
        from raasta.reporting.exports import work_orders_csv

        r = repo(corridor_id)
        text = work_orders_csv(r, r.plan(plan_id), sessions.get(sid).entries)
        return _csv(text, f"{corridor_id}_{plan_id}_work_orders.csv")

    # -- live plan -------------------------------------------------------------------------------
    @app.post("/corridors/{corridor_id}/plan")
    @limiter.limit(PLAN_RATE)
    def post_plan(request: Request, corridor_id: str, body: PlanRequest) -> dict[str, Any]:
        return _plan(repo(corridor_id), body)

    def _plan(r: FileRepo, body: PlanRequest) -> dict[str, Any]:
        items = r.interventions(body.scenario)
        pc = cfg.pipeline.planning
        plan = solve(
            items, body.budget_inr, lam=body.lambda_safety, enforce_must_do=body.must_do_policy,
            min_benefit_cost_ratio=pc.min_benefit_cost_ratio, time_limit_s=pc.time_limit_s,
            segment_lengths=r.segment_lengths(),
        )  # fmt: skip
        doc = plan_json(plan, items)
        doc["params"]["outcome"] = doc["params"].pop("status")
        doc["params"]["scenario"] = body.scenario
        doc["selected_iv_ids"] = plan.selected
        return doc

    # -- video uploads (ADR-018) --------------------------------------------------------------------
    def _register(corridor_id: str) -> None:
        from raasta.core.config import load_config

        repos[corridor_id] = FileRepo.latest(
            data_dir, load_config(config_dir, data_dir / "corridors"), corridor_id
        )

    add_upload_routes(app, data_dir, allowed=allow_uploads, max_video_bytes=max_upload_mb << 20,
                      on_done=_register, config_dir=config_dir)  # fmt: skip
    add_bridge_routes(app, data_dir, limiter)
    add_feature_routes(app, data_dir, limiter, lambda cid: repo(cid).run_dir, config_dir)

    # -- reviews and the audit log -----------------------------------------------------------------
    def _check_item(r: FileRepo, item_type: str, item_id: str) -> None:
        if item_type == "finding":
            r.finding(item_id)
        elif item_type == "segment":
            r.segment(item_id)
        else:
            ids = set(r.interventions("standard")["iv_id"]) | set(
                r.interventions("pre_monsoon")["iv_id"]
            )
            if item_id not in ids:
                raise NotFoundError(f"plan item {item_id}")

    @app.post("/corridors/{corridor_id}/reviews")
    def post_review(
        corridor_id: str, body: ReviewRequest, sid: str = Depends(session_id)
    ) -> dict[str, Any]:
        r = repo(corridor_id)
        _check_item(r, body.item_type, body.item_id)
        try:
            entry = sessions.get(sid).append(
                actor=body.reviewer_name, action=f"review.{body.decision}",
                payload={"corridor": corridor_id, "run": r.run_id, **body.model_dump(exclude={"reviewer_name"})},
            )  # fmt: skip
        except OverflowError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return entry

    @app.post("/corridors/{corridor_id}/signoff")
    @limiter.limit(PLAN_RATE)
    def post_signoff(
        request: Request, corridor_id: str, body: SignoffRequest, sid: str = Depends(session_id)
    ) -> dict[str, Any]:
        """The engineer signs a plan: refused until every critical finding has a decision in this session. The
        plan is solved again here, so what is signed is what the server computed, and its hash goes in the log."""
        r = repo(corridor_id)
        log = sessions.get(sid)
        decided = {
            str(e["payload"].get("item_id"))
            for e in log.entries
            if e["action"].startswith("review.") and e["payload"].get("corridor") == corridor_id
        }
        open_ = [
            f["finding_id"] for f in r.findings(None, "critical")
            if f["finding_type"] in REVIEWABLE and f["finding_id"] not in decided
        ]  # fmt: skip
        if open_:
            raise HTTPException(
                status_code=409, detail=f"{len(open_)} critical findings have no decision yet"
            )
        doc = _plan(r, body)
        signed = {
            "corridor": corridor_id, "run": r.run_id, "scenario": body.scenario,
            "budget_inr": body.budget_inr, "lambda_safety": body.lambda_safety,
            "selected_iv_ids": doc["selected_iv_ids"], "cost_inr": doc["totals"]["cost_inr"],
            "benefit_inr": doc["totals"]["benefit_inr"],
        }  # fmt: skip
        digest = hashlib.sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest()
        try:
            entry = log.append(
                actor=body.engineer_name, action="plan.signoff",
                payload={**signed, "designation": body.designation, "note": body.note, "plan_sha256": digest},
            )  # fmt: skip
        except OverflowError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"entry": entry, "plan": doc}

    @app.get("/audit-log")
    def get_audit_log(verify: bool = False, sid: str = Depends(session_id)) -> dict[str, Any]:
        log = sessions.get(sid)
        out: dict[str, Any] = {"entries": log.entries}
        if verify:
            out["verification"] = log.verify()
        return out

    @app.post("/reset-demo")
    def reset_demo(sid: str = Depends(session_id)) -> dict[str, Any]:
        sessions.reset(sid)
        return {"reset": True}

    if static_dir is not None and (static_dir / "index.html").is_file():
        from fastapi.staticfiles import StaticFiles

        app.mount(
            "/", StaticFiles(directory=static_dir, html=True), name="web"
        )  # after the API routes

        @app.middleware("http")
        async def _no_stale_page(request: Request, call_next: Any) -> Response:
            # the page names its hashed bundles; it must be re-checked so a redeploy reaches every browser
            response: Response = await call_next(request)
            if request.url.path in ("/", "/index.html"):
                response.headers["Cache-Control"] = "no-cache"
            return response

    return app


def uploads_allowed(env: Mapping[str, str]) -> bool:
    """Video uploads are on by default, in the hosted image too (an analysis takes minutes per km on a small CPU
    host, and that is accepted). ``RAASTA_ALLOW_UPLOADS=0`` switches them off, for example on a public host that
    should not take large files."""
    return env.get("RAASTA_ALLOW_UPLOADS", "1") == "1"


def app_from_env() -> FastAPI:
    """Entry point for ``uvicorn raasta.api.app:app_from_env --factory`` (settings from the environment)."""
    from raasta.core.config import load_config

    origins = [o for o in os.environ.get("RAASTA_CORS_ORIGINS", "").split(",") if o]
    corridors = [c for c in os.environ.get("RAASTA_CORRIDORS", "").split(",") if c] or None
    from raasta.core.paths import data_dir, metrics_dir

    data = data_dir()
    return create_app(
        data,
        load_config(None, data / "corridors"),
        corridors,
        metrics_dir=metrics_dir(),
        cors_origins=origins or None,
        hosted=os.environ.get("RAASTA_ENV") == "hosted",
        allow_uploads=uploads_allowed(os.environ),
        max_upload_mb=int(os.environ.get("RAASTA_MAX_UPLOAD_MB", "2048")),
        static_dir=Path(os.environ["RAASTA_STATIC_DIR"])
        if os.environ.get("RAASTA_STATIC_DIR")
        else None,
    )
