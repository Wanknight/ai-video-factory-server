"""Thin OpenAI-compatible adapter layer for New API integration.

Shares the exact same Redis FairScheduler, SHA256 AssetStorage, VF_API_TOKEN(S) auth,
and audit/tasks.jsonl ledger as the native /v1/batches/* factory APIs.

Endpoints:
  - GET  /v1/models
  - POST /v1/images/generations
  - POST /v1/images/edits
  - POST /v1/audio/speech
  - POST /v1/videos
  - GET  /v1/videos/{video_id}
  - GET  /v1/videos/{video_id}/content
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .auth import AuthPrincipal, authenticate_request, ensure_project_permission, extract_client_ip
from .config import Settings
from .scheduler import FairScheduler
from .schemas import Priority, TaskStatus
from .storage import AssetStorage, parse_range_header

_SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$")

# Friendly OpenAI/New API model aliases -> canonical factory model_id
_MODEL_ALIAS_MAP = {
    "tts-1": "qwen3-tts-asr",
    "tts-1-hd": "qwen3-tts-asr",
    "qwen3-tts": "qwen3-tts-asr",
    "qwen-tts": "qwen3-tts-asr",
    "qwen-image-t2i": "qwen-image",
    "wan2.2-i2v": "wan22",
    "wan22-i2v": "wan22",
}


class OpenAIImageGenerationRequest(BaseModel):
    model: str = "qwen-image"
    prompt: str = Field(..., min_length=1)
    n: int = Field(default=1, ge=1, le=8)
    size: str = "1024x1024"
    response_format: str = "b64_json"  # "b64_json" | "url"
    negative_prompt: str = ""
    seed: Optional[int] = None
    steps: Optional[int] = Field(default=None, ge=1, le=100)
    cfg: Optional[float] = None
    use_cache: bool = True


class OpenAISpeechRequest(BaseModel):
    model: str = "qwen3-tts"
    input: str = Field(..., min_length=1)
    voice: str = "vivian"
    response_format: str = "wav"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    instructions: str = ""
    language: str = "Chinese"
    use_cache: bool = True


class OpenAIVideoCreateRequest(BaseModel):
    model: str = "wan22"
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    size: str = "720x1280"
    seconds: float = Field(default=4.0, gt=0, le=5.0)
    fps: int = Field(default=16, ge=8, le=30)
    steps: Optional[int] = Field(default=None, ge=1, le=60)
    cfg: Optional[float] = None
    mode: str = "final"
    seed: Optional[int] = None
    image_asset_id: Optional[str] = None
    image_base64: Optional[str] = None
    use_cache: bool = True


def _parse_size(size: str, *, default: Tuple[int, int] = (1024, 1024), align: int = 8) -> Tuple[int, int]:
    if not size:
        return default
    m = _SIZE_RE.match(size)
    if not m:
        raise ValueError(f"Invalid size '{size}', expected format WIDTHxHEIGHT (e.g. '1024x1024' or '720x1280')")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 64 or h < 64 or w > 4096 or h > 4096:
        raise ValueError(f"Resolution out of range: {w}x{h}")
    w = max(align, (w // align) * align)
    h = max(align, (h // align) * align)
    return w, h


def _resolve_project_id(request: Request, principal: AuthPrincipal) -> str:
    explicit = request.headers.get("x-vf-project-id", "").strip()
    if explicit:
        ensure_project_permission(principal, explicit)
        return explicit
    default_env = os.getenv("VF_OPENAI_PROJECT_ID", "").strip()
    if default_env and principal.can_access_project(default_env):
        return default_env
    if principal.role != "admin" and principal.allowed_projects and "*" not in principal.allowed_projects:
        return principal.allowed_projects[0]
    return f"openai_{principal.user}"


def _canonical_model(model: str) -> str:
    key = (model or "").strip()
    return _MODEL_ALIAS_MAP.get(key.lower(), key)


def _decode_data_url_or_b64(raw: str) -> Tuple[bytes, str]:
    text = raw.strip()
    ext = "png"
    if text.startswith("data:") and "," in text:
        header, text = text.split(",", 1)
        if "jpeg" in header or "jpg" in header:
            ext = "jpg"
        elif "webp" in header:
            ext = "webp"
    return base64.b64decode(text), ext


def _video_status_payload(task: Dict[str, Any], cfg: Settings) -> Dict[str, Any]:
    raw_status = task.get("status", "queued")
    status_map = {
        "queued": "queued",
        "running": "in_progress",
        "succeeded": "completed",
        "failed": "failed",
        "canceled": "failed",
    }
    out_id = task.get("output_asset_id")
    cs_id = task.get("contact_sheet_id")
    progress = 100 if raw_status == "succeeded" else (50 if raw_status == "running" else 0)
    return {
        "id": task["task_id"],
        "object": "video",
        "model": task.get("model_id"),
        "status": status_map.get(raw_status, raw_status),
        "progress": progress,
        "created_at": int(task.get("created_at") or time.time()),
        "completed_at": int(task["finished_at"]) if task.get("finished_at") else None,
        "video_url": cfg.build_asset_url(out_id) if out_id else None,
        "content_url": f"/v1/videos/{task['task_id']}/content" if out_id else None,
        "contact_sheet_url": cfg.build_asset_url(cs_id) if cs_id else None,
        "output_asset_id": out_id,
        "infer_sec": task.get("infer_sec"),
        "peak_vram_gb": task.get("peak_vram_gb"),
        "cache_hit": bool(task.get("cache_hit", False)),
        "error": {"message": task["error"]} if task.get("error") else None,
    }


async def _wait_for_batch(
    scheduler: FairScheduler,
    batch_id: str,
    *,
    timeout_sec: float,
    poll_interval: float = 0.25,
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    while True:
        data = scheduler.get_batch_status(batch_id)
        if data is None:
            raise HTTPException(status_code=500, detail=f"Batch '{batch_id}' vanished while waiting")
        if data["status"] in {"completed", "partial_failed", "canceled"}:
            return data
        if time.monotonic() >= deadline:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"Task batch '{batch_id}' timed out after {timeout_sec:.0f}s",
            )
        await asyncio.sleep(poll_interval)


def create_openai_compat_router(
    cfg: Settings,
    storage: AssetStorage,
    scheduler: FairScheduler,
) -> APIRouter:
    router = APIRouter(tags=["openai-compat"])
    wait_timeout = float(os.getenv("VF_OPENAI_WAIT_TIMEOUT_SEC", "300"))

    def require_auth(request: Request) -> AuthPrincipal:
        return authenticate_request(request, cfg)

    # ------------------------------------------------------------------
    # GET /v1/models
    # ------------------------------------------------------------------

    @router.get("/v1/models")
    def list_models(_principal: AuthPrincipal = Depends(require_auth)) -> Dict[str, Any]:
        active_pools = cfg.pools_with_cards()
        now_i = int(time.time())
        seen = set()
        data: List[Dict[str, Any]] = []

        def _add(model_id: str, pool_name: str) -> None:
            if model_id in seen:
                return
            seen.add(model_id)
            data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": now_i,
                    "owned_by": f"zhenwu-810e:{pool_name}",
                }
            )

        for pool_name in cfg.pool_names():
            if pool_name not in active_pools:
                continue
            pool_cfg = cfg.pools[pool_name]
            _add(pool_cfg.default_model_id, pool_name)
            if pool_name == "audio":
                _add("qwen3-tts", pool_name)
                _add("tts-1", pool_name)

        return {"object": "list", "data": data}

    # ------------------------------------------------------------------
    # POST /v1/images/generations
    # ------------------------------------------------------------------

    @router.post("/v1/images/generations")
    async def images_generations(
        req: OpenAIImageGenerationRequest,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        project_id = _resolve_project_id(request, principal)
        source_ip = extract_client_ip(request, cfg)
        model_id = _canonical_model(req.model)
        try:
            w, h = _parse_size(req.size, default=(1024, 1024), align=8)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tasks: List[Dict[str, Any]] = []
        for i in range(req.n):
            params: Dict[str, Any] = {"width": w, "height": h}
            if req.steps is not None:
                params["steps"] = req.steps
            if req.cfg is not None:
                params["cfg"] = req.cfg
            tasks.append(
                {
                    "task_type": "gen_image",
                    "model_id": model_id,
                    "prompt": req.prompt,
                    "negative_prompt": req.negative_prompt,
                    "params": params,
                    "seed": (req.seed + i) if req.seed is not None else None,
                    "meta": {"api": "openai_images_generations"},
                }
            )

        try:
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=req.use_cache,
                tasks=tasks,
                owner=principal.user,
                source_ip=source_ip,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
        items: List[Dict[str, Any]] = []
        for t in batch["tasks"]:
            if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
                raise HTTPException(
                    status_code=502,
                    detail=f"Image generation failed ({t['task_id']}): {t.get('error') or t['status']}",
                )
            out_id = t["output_asset_id"]
            if req.response_format == "url":
                items.append({"url": cfg.build_asset_url(out_id), "revised_prompt": req.prompt})
            else:
                resolved = storage.resolve_asset(out_id)
                if resolved is None:
                    raise HTTPException(status_code=500, detail=f"Generated asset missing: {out_id}")
                raw = resolved[0].read_bytes()
                items.append({"b64_json": base64.b64encode(raw).decode("ascii"), "revised_prompt": req.prompt})

        return {"created": int(time.time()), "data": items}

    # ------------------------------------------------------------------
    # POST /v1/images/edits
    # ------------------------------------------------------------------

    @router.post("/v1/images/edits")
    async def images_edits(
        request: Request,
        image: UploadFile = File(...),
        prompt: str = Form(...),
        model: str = Form("qwen-image-edit"),
        size: str = Form("1024x1024"),
        response_format: str = Form("b64_json"),
        negative_prompt: str = Form(""),
        seed: Optional[int] = Form(None),
        enable_cutout: bool = Form(True),
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        project_id = _resolve_project_id(request, principal)
        source_ip = extract_client_ip(request, cfg)
        model_id = _canonical_model(model)
        try:
            w, h = _parse_size(size, default=(1024, 1024), align=8)
            in_meta = await storage.save_upload(image)
        except (ValueError, OverflowError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=True,
                tasks=[
                    {
                        "task_type": "edit_image",
                        "model_id": model_id,
                        "input_asset_ids": [in_meta["asset_id"]],
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "params": {"width": w, "height": h, "enable_cutout": enable_cutout},
                        "seed": seed,
                        "meta": {"api": "openai_images_edits"},
                    }
                ],
                owner=principal.user,
                source_ip=source_ip,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
        t = batch["tasks"][0]
        if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
            raise HTTPException(
                status_code=502,
                detail=f"Image edit failed ({t['task_id']}): {t.get('error') or t['status']}",
            )
        out_id = t["output_asset_id"]
        if response_format == "url":
            item: Dict[str, Any] = {"url": cfg.build_asset_url(out_id)}
        else:
            resolved = storage.resolve_asset(out_id)
            if resolved is None:
                raise HTTPException(status_code=500, detail=f"Generated asset missing: {out_id}")
            item = {"b64_json": base64.b64encode(resolved[0].read_bytes()).decode("ascii")}
        return {"created": int(time.time()), "data": [item]}

    # ------------------------------------------------------------------
    # POST /v1/audio/speech
    # ------------------------------------------------------------------

    @router.post("/v1/audio/speech")
    async def audio_speech(
        req: OpenAISpeechRequest,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Response:
        project_id = _resolve_project_id(request, principal)
        source_ip = extract_client_ip(request, cfg)
        model_id = _canonical_model(req.model)

        try:
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=req.use_cache,
                tasks=[
                    {
                        "task_type": "gen_audio",
                        "model_id": model_id,
                        "prompt": req.input,
                        "params": {
                            "voice": req.voice,
                            "speed": req.speed,
                            "instruct": req.instructions,
                            "language": req.language,
                        },
                        "meta": {"api": "openai_audio_speech"},
                    }
                ],
                owner=principal.user,
                source_ip=source_ip,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
        t = batch["tasks"][0]
        if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
            raise HTTPException(
                status_code=502,
                detail=f"Audio generation failed ({t['task_id']}): {t.get('error') or t['status']}",
            )
        resolved = storage.resolve_asset(t["output_asset_id"])
        if resolved is None:
            raise HTTPException(status_code=500, detail="Generated WAV missing")
        audio_bytes = resolved[0].read_bytes()
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={"Content-Disposition": 'inline; filename="speech.wav"'},
        )

    # ------------------------------------------------------------------
    # POST /v1/videos  |  GET /v1/videos/{id}  |  GET /v1/videos/{id}/content
    # ------------------------------------------------------------------

    @router.post("/v1/videos")
    async def create_video(
        req: OpenAIVideoCreateRequest,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        project_id = _resolve_project_id(request, principal)
        source_ip = extract_client_ip(request, cfg)
        model_id = _canonical_model(req.model)
        try:
            w, h = _parse_size(req.size, default=(720, 1280), align=16)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        input_ids: List[str] = []
        if req.image_asset_id:
            if not storage.asset_exists(req.image_asset_id):
                raise HTTPException(status_code=400, detail=f"image_asset_id not found: {req.image_asset_id}")
            input_ids.append(req.image_asset_id)
        elif req.image_base64:
            try:
                raw, ext = _decode_data_url_or_b64(req.image_base64)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image_base64: {exc}") from exc
            saved = storage.save_bytes(raw, ext, original_name=f"ref.{ext}")
            input_ids.append(saved["asset_id"])

        mode = req.mode
        if mode == "draft" and not os.getenv("VF_WAN22_LORA_PATH", "").strip():
            # Respect Wan2.2 guard: default to final when Lightning LoRA is not configured.
            mode = "final"

        num_frames = int(round(req.fps * req.seconds)) + 1
        params: Dict[str, Any] = {
            "mode": mode,
            "width": w,
            "height": h,
            "fps": req.fps,
            "duration_sec": req.seconds,
            "num_frames": num_frames,
        }
        if req.steps is not None:
            params["steps"] = req.steps
        if req.cfg is not None:
            params["cfg"] = req.cfg

        try:
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=req.use_cache,
                tasks=[
                    {
                        "task_type": "i2v",
                        "model_id": model_id,
                        "input_asset_ids": input_ids,
                        "prompt": req.prompt,
                        "negative_prompt": req.negative_prompt,
                        "params": params,
                        "seed": req.seed,
                        "meta": {"api": "openai_videos"},
                    }
                ],
                owner=principal.user,
                source_ip=source_ip,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        task = scheduler.get_task(sub["task_ids"][0])
        if task is None:
            raise HTTPException(status_code=500, detail="Created task vanished")
        return _video_status_payload(task, cfg)

    @router.get("/v1/videos/{video_id}")
    def get_video(
        video_id: str,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        task = scheduler.get_task(video_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Video task not found")
        ensure_project_permission(principal, task["project_id"])
        return _video_status_payload(task, cfg)

    @router.get("/v1/videos/{video_id}/content")
    def get_video_content(
        video_id: str,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> StreamingResponse:
        task = scheduler.get_task(video_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Video task not found")
        ensure_project_permission(principal, task["project_id"])
        out_id = task.get("output_asset_id")
        if task.get("status") != TaskStatus.SUCCEEDED.value or not out_id:
            raise HTTPException(status_code=409, detail=f"Video not ready (status={task.get('status')})")
        resolved = storage.resolve_asset(out_id)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Video artifact missing")
        path, meta = resolved
        file_size = int(meta["size_bytes"])
        range_header = request.headers.get("range")
        base_headers = {
            "Accept-Ranges": "bytes",
            "Content-Disposition": f'inline; filename="{video_id}.mp4"',
        }
        if range_header and file_size > 0:
            try:
                start, end = parse_range_header(range_header, file_size)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                    detail=str(exc),
                    headers={"Content-Range": f"bytes */{file_size}"},
                ) from exc
            return StreamingResponse(
                storage.iter_file_range(path, start, end),
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                media_type="video/mp4",
                headers={
                    **base_headers,
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Content-Length": str(end - start + 1),
                },
            )
        return StreamingResponse(
            storage.iter_file_range(path, 0, max(file_size - 1, 0)) if file_size > 0 else iter([b""]),
            status_code=status.HTTP_200_OK,
            media_type="video/mp4",
            headers={**base_headers, "Content-Length": str(file_size)},
        )

    return router
