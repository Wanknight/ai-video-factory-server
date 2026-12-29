"""FastAPI gateway exposing the 10 standard /v1 endpoints, /healthz, /dashboard, and metrics."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import redis
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from postproc.contact_sheet import IMAGE_EXTS, VIDEO_EXTS, build_experiment_visuals

from .api_keys import ApiKeyStore
from .auth import AuthPrincipal, authenticate_request, ensure_project_permission, ensure_scope, extract_client_ip
from .compat_openai import (
    OpenAIAPIError,
    build_external_openapi_schema,
    create_openai_compat_router,
)
from .config import Settings, check_insecure_startup, load_settings
from .dashboard import DASHBOARD_HTML
from .mcp_endpoint import create_mcp_router
from .metrics import compute_model_metrics, render_prometheus_metrics
from .scheduler import FairScheduler
from pydantic import BaseModel, Field
from .schemas import (
    AssetUploadResponse,
    BatchCancelResponse,
    BatchStatusResponse,
    BatchSubmitRequest,
    BatchSubmitResponse,
    ExperimentStatusResponse,
    ExperimentSweepRequest,
    ExperimentSweepResponse,
    ExperimentVariantResult,
    GpuCardStatus,
    ModelMetricsResponse,
    PoolQueueDepth,
    ProjectCancelResponse,
    ProjectsResponse,
    SystemStatusResponse,
)
from .storage import AssetStorage, parse_range_header


class _CreateApiKeyRequest(BaseModel):
    user: str = Field(..., min_length=1, max_length=64)
    name: str = ""
    role: str = "user"  # "user" | "admin"
    scopes: Optional[List[str]] = None
    allowed_projects: Optional[List[str]] = None
    allowed_models: Optional[List[str]] = None
    rpm_limit: int = Field(default=60, ge=0, le=10000)
    ttl_sec: Optional[int] = Field(default=None, ge=60)


def _get_disk_stats(path: Path) -> Dict[str, float]:
    usage = shutil.disk_usage(path)
    gib = 1024 ** 3
    return {
        "disk_total_gb": round(usage.total / gib, 2),
        "disk_used_gb": round(usage.used / gib, 2),
        "disk_free_gb": round(usage.free / gib, 2),
    }


def create_app(
    *,
    settings: Optional[Settings] = None,
    redis_client: Optional[Any] = None,
    enable_reaper: bool = True,
) -> FastAPI:
    cfg = settings or load_settings()
    r_client = redis_client or redis.Redis.from_url(cfg.redis_url, decode_responses=True)
    storage = AssetStorage(cfg, r_client)
    scheduler = FairScheduler(cfg, r_client, storage)
    api_keys = ApiKeyStore(r_client)

    async def _reaper_loop() -> None:
        while True:
            await asyncio.sleep(max(cfg.heartbeat_reaper_interval_sec, 1))
            try:
                scheduler.reap_stale_workers()
            except Exception:
                # Never crash gateway background loop on transient Redis errors.
                pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Runs when the gateway is actually served (uvicorn), not on a plain import, so
        # importing this module for create_app() in tests never trips the guard.
        refusal = check_insecure_startup(cfg)
        if refusal is not None:
            raise RuntimeError(refusal)
        task: Optional[asyncio.Task[None]] = None
        if enable_reaper:
            task = asyncio.create_task(_reaper_loop())
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(
        title="Video Factory Gateway (16× Zhenwu 810E)",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.redis = r_client
    app.state.storage = storage
    app.state.scheduler = scheduler
    app.state.api_keys = api_keys

    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials="*" not in cfg.cors_origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "X-API-Key",
                "X-VF-Owner",
                "X-VF-Project-Id",
                "X-VF-Tenant",
                "Mcp-Session-Id",
                "Range",
            ],
            expose_headers=[
                "X-VF-Batch-Id",
                "X-VF-Task-Id",
                "X-VF-Cache-Hit",
                "X-VF-ASR-Timestamps",
                "Mcp-Session-Id",
                "Content-Range",
                "Accept-Ranges",
                "Content-Disposition",
            ],
        )

    @app.exception_handler(OpenAIAPIError)
    async def _openai_error_handler(_request: Request, exc: OpenAIAPIError) -> JSONResponse:
        return exc.to_response()

    def require_auth(request: Request) -> AuthPrincipal:
        return authenticate_request(request, cfg)

    # ------------------------------------------------------------------
    # Health & Lightweight Built-in Dashboard (relay-friendly)
    # ------------------------------------------------------------------

    @app.get("/healthz")
    def healthz() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/openapi-external.json", include_in_schema=False)
    def openapi_external() -> Dict[str, Any]:
        return build_external_openapi_schema(app)

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    # ------------------------------------------------------------------
    # 1. POST /v1/assets/upload
    # 2. GET  /v1/assets/{asset_id} (HTTP Range supported)
    # ------------------------------------------------------------------

    @app.post("/v1/assets/upload", response_model=AssetUploadResponse)
    async def upload_asset(
        file: UploadFile = File(...),
        _principal: AuthPrincipal = Depends(require_auth),
    ) -> AssetUploadResponse:
        try:
            meta = await storage.save_upload(file)
        except OverflowError as exc:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)) from exc
        return AssetUploadResponse(
            asset_id=meta["asset_id"],
            sha256=meta["sha256"],
            ext=meta["ext"],
            size_bytes=meta["size_bytes"],
            url=meta["url"],
            deduplicated=bool(meta.get("deduplicated", False)),
        )

    @app.get("/v1/assets/{asset_id}")
    def download_asset(
        asset_id: str,
        request: Request,
        exp: Optional[int] = Query(default=None),
        sig: Optional[str] = Query(default=None),
    ) -> StreamingResponse:
        if exp is not None or sig is not None:
            if exp is None or sig is None or not cfg.verify_asset_signature(asset_id, exp, sig):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or expired asset signature",
                )
        else:
            authenticate_request(request, cfg)
        resolved = storage.resolve_asset(asset_id)
        if resolved is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")
        path, meta = resolved
        file_size = int(meta["size_bytes"])
        mime_type = str(meta["mime_type"])
        filename = f"{meta['sha256']}.{meta['ext']}"

        range_header = request.headers.get("range")
        base_headers = {
            "Accept-Ranges": "bytes",
            "ETag": f'"{meta["sha256"]}"',
            "Content-Disposition": f'inline; filename="{filename}"',
        }

        if range_header and file_size > 0:
            try:
                start, end = parse_range_header(range_header, file_size)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                    detail=str(exc),
                    headers={"Content-Range": f"bytes */{file_size}"},
                ) from exc
            content_length = end - start + 1
            headers = {
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(content_length),
            }
            return StreamingResponse(
                storage.iter_file_range(path, start, end),
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                media_type=mime_type,
                headers=headers,
            )

        headers = {**base_headers, "Content-Length": str(file_size)}
        return StreamingResponse(
            storage.iter_file_range(path, 0, max(file_size - 1, 0)) if file_size > 0 else iter([b""]),
            status_code=status.HTTP_200_OK,
            media_type=mime_type,
            headers=headers,
        )

    # ------------------------------------------------------------------
    # 3. POST /v1/batches/submit
    # 4. GET  /v1/batches/{batch_id}
    # 5. POST /v1/batches/{batch_id}/cancel
    # ------------------------------------------------------------------

    @app.post("/v1/batches/submit", response_model=BatchSubmitResponse)
    def submit_batch(
        req: BatchSubmitRequest,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> BatchSubmitResponse:
        ensure_project_permission(principal, req.project_id)
        owner = req.owner or principal.user
        source_ip = extract_client_ip(request, cfg)
        try:
            res = scheduler.submit_batch(
                project_id=req.project_id,
                priority=req.priority,
                use_cache=req.use_cache,
                tasks=[t.model_dump() for t in req.tasks],
                owner=owner,
                source_ip=source_ip,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return BatchSubmitResponse(**res)

    @app.get("/v1/batches/{batch_id}", response_model=BatchStatusResponse)
    def get_batch(
        batch_id: str,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> BatchStatusResponse:
        data = scheduler.get_batch_status(batch_id)
        if data is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch not found")
        ensure_project_permission(principal, data["project_id"])
        return BatchStatusResponse(**data)

    @app.post("/v1/batches/{batch_id}/cancel", response_model=BatchCancelResponse)
    def cancel_batch(
        batch_id: str,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> BatchCancelResponse:
        data = scheduler.get_batch_status(batch_id)
        if data is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch not found")
        ensure_project_permission(principal, data["project_id"])
        count = scheduler.cancel_batch(batch_id)
        return BatchCancelResponse(batch_id=batch_id, canceled_task_count=int(count or 0))

    # ------------------------------------------------------------------
    # 6. POST /v1/experiments/sweep
    # 7. GET  /v1/experiments/{exp_id}
    # ------------------------------------------------------------------

    @app.post("/v1/experiments/sweep", response_model=ExperimentSweepResponse)
    def submit_sweep(
        req: ExperimentSweepRequest,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> ExperimentSweepResponse:
        ensure_project_permission(principal, req.project_id)
        owner = req.owner or principal.user
        source_ip = extract_client_ip(request, cfg)
        try:
            res = scheduler.submit_experiment_sweep(req, owner=owner, source_ip=source_ip)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return ExperimentSweepResponse(**res)

    @app.get("/v1/experiments/{exp_id}", response_model=ExperimentStatusResponse)
    def get_experiment(
        exp_id: str,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> ExperimentStatusResponse:
        exp_raw = scheduler.get_experiment_raw(exp_id)
        if exp_raw is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found")
        ensure_project_permission(principal, exp_raw["project_id"])

        batch = scheduler.get_batch_status(exp_raw["batch_id"])
        if batch is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment batch not found")

        variants_meta = json.loads(exp_raw.get("variants_json") or "[]")
        task_map = {t["task_id"]: t for t in batch["tasks"]}

        # Auto-build contact sheets & comparison grid once all variants reach terminal state.
        comparison_grid_id: Optional[str] = exp_raw.get("comparison_grid_id") or None
        if comparison_grid_id and not storage.asset_exists(comparison_grid_id):
            comparison_grid_id = None

        is_terminal = batch["status"] in {"completed", "partial_failed"}
        if is_terminal and comparison_grid_id is None:
            media_entries: List[Dict[str, Any]] = []
            for vm in variants_meta:
                task = task_map.get(vm["task_id"])
                if not task or not task.get("output_asset_id"):
                    continue
                resolved = storage.resolve_asset(task["output_asset_id"])
                if resolved is None:
                    continue
                path, _ = resolved
                if path.suffix.lower() in VIDEO_EXTS | IMAGE_EXTS:
                    media_entries.append(
                        {
                            "task_id": task["task_id"],
                            "label": vm["label"],
                            "media_path": path,
                        }
                    )
            if media_entries:
                try:
                    with tempfile.TemporaryDirectory(prefix="vf_exp_") as td:
                        sheet_outputs, grid_path = build_experiment_visuals(media_entries, Path(td))
                        for tid, sp in sheet_outputs:
                            if sp.exists():
                                saved = storage.save_file(sp, ext="jpg", original_name=sp.name)
                                r_client.hset(f"task:{tid}", "contact_sheet_id", saved["asset_id"])
                                task_map[tid]["contact_sheet_id"] = saved["asset_id"]
                                task_map[tid]["contact_sheet_url"] = saved["url"]
                        if grid_path and grid_path.exists():
                            saved_grid = storage.save_file(
                                grid_path, ext="jpg", original_name=f"{exp_id}_grid.jpg"
                            )
                            comparison_grid_id = saved_grid["asset_id"]
                            scheduler.set_experiment_grid(exp_id, comparison_grid_id)
                except Exception:
                    # Do not break polling if ffmpeg/image processing fails on a corrupt artifact.
                    pass

        variant_results: List[ExperimentVariantResult] = []
        contact_sheet_ids: List[str] = []
        for vm in variants_meta:
            task = task_map.get(vm["task_id"])
            if not task:
                continue
            cs_id = task.get("contact_sheet_id")
            if cs_id:
                contact_sheet_ids.append(cs_id)
            variant_results.append(
                ExperimentVariantResult(
                    index=vm["index"],
                    label=vm["label"],
                    task_id=task["task_id"],
                    model_id=task["model_id"],
                    pool=task["pool"],
                    status=task["status"],
                    variant_overrides=vm.get("overrides") or {},
                    output_asset_id=task.get("output_asset_id"),
                    output_url=task.get("output_url"),
                    contact_sheet_id=cs_id,
                    contact_sheet_url=task.get("contact_sheet_url"),
                    infer_sec=task.get("infer_sec"),
                    peak_vram_gb=task.get("peak_vram_gb"),
                    cache_hit=bool(task.get("cache_hit", False)),
                    error=task.get("error"),
                )
            )

        return ExperimentStatusResponse(
            exp_id=exp_id,
            batch_id=exp_raw["batch_id"],
            project_id=exp_raw["project_id"],
            mode=exp_raw["mode"],
            status=batch["status"],
            variant_count=int(exp_raw.get("variant_count") or len(variant_results)),
            summary=batch["summary"],
            contact_sheet_ids=contact_sheet_ids,
            comparison_grid_id=comparison_grid_id,
            comparison_grid_url=cfg.build_asset_url(comparison_grid_id) if comparison_grid_id else None,
            variants=variant_results,
        )

    # ------------------------------------------------------------------
    # 8. GET  /v1/projects
    # 9. POST /v1/projects/{project_id}/cancel
    # ------------------------------------------------------------------

    @app.get("/v1/projects", response_model=ProjectsResponse)
    def list_projects(
        principal: AuthPrincipal = Depends(require_auth),
    ) -> ProjectsResponse:
        summary = scheduler.get_projects_summary()
        if principal.role != "admin" and principal.allowed_projects is not None and "*" not in principal.allowed_projects:
            summary["projects"] = [p for p in summary["projects"] if p["project_id"] in principal.allowed_projects]
        return ProjectsResponse(**summary)

    @app.post("/v1/projects/{project_id}/cancel", response_model=ProjectCancelResponse)
    def cancel_project(
        project_id: str,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> ProjectCancelResponse:
        ensure_project_permission(principal, project_id)
        count = scheduler.cancel_project(project_id)
        return ProjectCancelResponse(project_id=project_id, canceled_count=count)

    # ------------------------------------------------------------------
    # 10. GET /v1/system/status
    # ------------------------------------------------------------------

    @app.get("/v1/system/status", response_model=SystemStatusResponse)
    def system_status(
        _principal: AuthPrincipal = Depends(require_auth),
    ) -> SystemStatusResponse:
        gpus = scheduler.get_gpu_statuses()
        depths = scheduler.get_queue_depths()
        online = sum(1 for g in gpus if g["status"] in {"online", "busy"})
        busy = sum(1 for g in gpus if g["status"] == "busy")
        offline = sum(1 for g in gpus if g["status"] == "offline")
        disk = _get_disk_stats(cfg.workspace_dir)

        pools: List[PoolQueueDepth] = []
        for pool_name in cfg.pool_names():
            p_gpus = [g for g in gpus if g["pool"] == pool_name]
            p_online = sum(1 for g in p_gpus if g["status"] in {"online", "busy"})
            d = depths.get(pool_name, {"total_queued": 0, "by_priority": {}})
            pools.append(
                PoolQueueDepth(
                    pool=pool_name,
                    total_queued=d["total_queued"],
                    by_priority=d["by_priority"],
                    online_gpus=p_online,
                    total_gpus=len(p_gpus),
                )
            )

        return SystemStatusResponse(
            profile=cfg.active_profile,
            total_gpus=len(gpus),
            online_gpus=online,
            busy_gpus=busy,
            offline_gpus=offline,
            disk_total_gb=disk["disk_total_gb"],
            disk_used_gb=disk["disk_used_gb"],
            disk_free_gb=disk["disk_free_gb"],
            auth_enabled=cfg.auth_enabled,
            timestamp=time.time(),
            gpus=[GpuCardStatus(**g) for g in gpus],
            pools=pools,
        )

    # ------------------------------------------------------------------
    # Monitoring endpoints: JSON aggregation + Prometheus plain-text export
    # ------------------------------------------------------------------

    @app.get("/v1/metrics/models", response_model=ModelMetricsResponse)
    def metrics_models(
        window_hours: float = Query(default=cfg.default_window_hours, ge=0.0, le=720.0),
        recent_limit: int = Query(default=30, ge=0, le=200),
        principal: AuthPrincipal = Depends(require_auth),
    ) -> ModelMetricsResponse:
        data = compute_model_metrics(cfg, window_hours=window_hours, recent_limit=recent_limit)
        if principal.role != "admin" and principal.allowed_projects is not None and "*" not in principal.allowed_projects:
            allowed = set(principal.allowed_projects)
            data["by_project"] = [p for p in data["by_project"] if p["project_id"] in allowed]
            data["recent_tasks"] = [t for t in data["recent_tasks"] if t.get("project_id") in allowed]
        return ModelMetricsResponse(**data)

    @app.get("/v1/metrics/prometheus", response_class=PlainTextResponse)
    def metrics_prometheus(
        window_hours: float = Query(default=cfg.default_window_hours, ge=0.0, le=720.0),
        _principal: AuthPrincipal = Depends(require_auth),
    ) -> PlainTextResponse:
        disk = _get_disk_stats(cfg.workspace_dir)
        text = render_prometheus_metrics(cfg, scheduler, disk, window_hours=window_hours)
        return PlainTextResponse(content=text, media_type="text/plain; version=0.0.4; charset=utf-8")

    # ------------------------------------------------------------------
    # Dynamic API key management (zero-restart create / list / revoke)
    # ------------------------------------------------------------------

    def _require_key_admin(principal: AuthPrincipal) -> None:
        if principal.role != "admin" and not principal.has_scope("admin:keys"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin role or 'admin:keys' scope is required",
            )

    @app.post("/v1/admin/keys", status_code=status.HTTP_201_CREATED)
    def create_api_key(
        req: _CreateApiKeyRequest,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        _require_key_admin(principal)
        try:
            return api_keys.create_key(
                user=req.user,
                name=req.name,
                role=req.role,
                scopes=req.scopes,
                allowed_projects=req.allowed_projects,
                allowed_models=req.allowed_models,
                rpm_limit=req.rpm_limit,
                ttl_sec=req.ttl_sec,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/admin/keys")
    def list_api_keys(principal: AuthPrincipal = Depends(require_auth)) -> Dict[str, Any]:
        _require_key_admin(principal)
        return {"data": api_keys.list_keys()}

    @app.get("/v1/admin/keys/{key_id}")
    def get_api_key(key_id: str, principal: AuthPrincipal = Depends(require_auth)) -> Dict[str, Any]:
        _require_key_admin(principal)
        rec = api_keys.get_key(key_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="API key not found")
        return rec

    @app.post("/v1/admin/keys/{key_id}/revoke")
    def revoke_api_key(key_id: str, principal: AuthPrincipal = Depends(require_auth)) -> Dict[str, Any]:
        _require_key_admin(principal)
        rec = api_keys.revoke_key(key_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="API key not found")
        return rec

    @app.delete("/v1/admin/keys/{key_id}")
    def delete_api_key(key_id: str, principal: AuthPrincipal = Depends(require_auth)) -> Dict[str, Any]:
        _require_key_admin(principal)
        ok = api_keys.delete_key(key_id)
        if not ok:
            raise HTTPException(status_code=404, detail="API key not found")
        return {"key_id": key_id, "deleted": True}

    # OpenAI-compatible adapter layer (for New API & dual-LAN proxy integration)
    app.include_router(create_openai_compat_router(cfg, storage, scheduler))
    # Remote Streamable HTTP MCP endpoint (/mcp, proxied through New API Nginx)
    app.include_router(create_mcp_router(cfg, storage, scheduler))

    return app


app = create_app()
