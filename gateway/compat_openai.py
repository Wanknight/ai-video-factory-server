"""OpenAI-compatible adapter layer for New API and dual-LAN reverse proxy clients.

Shares the exact same Redis FairScheduler, SHA256 AssetStorage, VF_API_TOKEN(S) auth,
and audit/tasks.jsonl ledger as the native /v1/batches/* factory APIs.

Endpoints:
  - GET    /v1/models
  - GET    /v1/models/{model_id}
  - POST   /v1/images/generations
  - POST   /v1/images/edits          (multipart/form-data OR application/json)
  - POST   /v1/audio/speech          (wav native; mp3 via ffmpeg when available)
  - POST   /v1/videos                (application/json OR multipart/form-data)
  - GET    /v1/videos
  - GET    /v1/videos/{video_id}
  - DELETE /v1/videos/{video_id}
  - GET    /v1/videos/{video_id}/content  (Bearer auth OR signed URL query)
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, FastAPI, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .auth import (
    AuthPrincipal,
    authenticate_request,
    extract_client_ip,
    extract_request_base_url,
)
from .config import Settings
from .scheduler import FairScheduler
from .schemas import Priority, TaskStatus
from .storage import AssetStorage, parse_range_header

_SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$")
_TENANT_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_VIDEO_TASK_TYPES = {"i2v", "video_i2v", "video_flf", "flf", "t2v", "video_t2v", "video_ref"}

_EXTERNAL_OPENAPI_PREFIXES = (
    "/healthz",
    "/v1/models",
    "/v1/images/",
    "/v1/audio/",
    "/v1/videos",
)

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


class OpenAIAPIError(Exception):
    """Error serialized in OpenAI's standard ``{"error": {...}}`` envelope."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: Optional[str] = None,
        param: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param

    def to_response(self) -> JSONResponse:
        return JSONResponse(
            status_code=self.status_code,
            content={
                "error": {
                    "message": self.message,
                    "type": self.error_type,
                    "param": self.param,
                    "code": self.code,
                }
            },
        )


class OpenAIImageGenerationRequest(BaseModel):
    model: str = "qwen-image"
    prompt: str = Field(..., min_length=1)
    n: int = Field(default=1, ge=1, le=8)
    size: str = "1024x1024"
    response_format: str = "b64_json"  # "b64_json" | "url"
    quality: Optional[str] = None
    style: Optional[str] = None
    output_format: Optional[str] = None
    user: Optional[str] = None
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
    instruct: Optional[str] = None
    language: str = "Chinese"
    user: Optional[str] = None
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
    user: Optional[str] = None
    image_asset_id: Optional[str] = None
    image_base64: Optional[str] = None
    input_reference: Optional[str] = None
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


def _sanitize_tenant(raw: Optional[str]) -> str:
    if not raw:
        return ""
    cleaned = _TENANT_SAFE_RE.sub("_", raw.strip()).strip("_-")
    return cleaned[:48]


def _can_access_compat_project(principal: AuthPrincipal, project_id: str) -> bool:
    if principal.can_access_project(project_id):
        return True
    if not principal.allowed_projects:
        return False
    # Allow sub-buckets namespaced under an allowed base project (e.g. proj_newapi__alice).
    for base in principal.allowed_projects:
        if project_id.startswith(f"{base}__"):
            return True
    return False


def _ensure_compat_project_permission(principal: AuthPrincipal, project_id: str) -> None:
    if not _can_access_compat_project(principal, project_id):
        raise OpenAIAPIError(
            status.HTTP_403_FORBIDDEN,
            f"User '{principal.user}' is not allowed to access project '{project_id}'",
            error_type="permission_error",
            code="project_forbidden",
        )


def _resolve_project_id(request: Request, principal: AuthPrincipal, *, body_user: Optional[str] = None) -> str:
    explicit = request.headers.get("x-vf-project-id", "").strip()
    if explicit:
        _ensure_compat_project_permission(principal, explicit)
        return explicit

    default_env = os.getenv("VF_OPENAI_PROJECT_ID", "").strip()
    if default_env and principal.can_access_project(default_env):
        base_project = default_env
    elif principal.role != "admin" and principal.allowed_projects and "*" not in principal.allowed_projects:
        base_project = principal.allowed_projects[0]
    else:
        base_project = f"openai_{principal.user}"

    # Split Fair Round-Robin queues per caller when multiple users share one New API token.
    tenant = _sanitize_tenant(request.headers.get("x-vf-tenant") or body_user)
    if tenant:
        return f"{base_project}__{tenant}"
    return base_project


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


def _resolve_ffmpeg_exe() -> Optional[str]:
    system_ff = shutil.which("ffmpeg")
    if system_ff:
        return system_ff
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return str(exe) if exe and Path(exe).exists() else None
    except Exception:
        return None


def _transcode_wav_to_mp3(wav_path: Path) -> bytes:
    ffmpeg = _resolve_ffmpeg_exe()
    if not ffmpeg:
        raise OpenAIAPIError(
            400,
            "response_format='mp3' requires ffmpeg (not found on server); use response_format='wav'",
            error_type="invalid_request_error",
            code="unsupported_format",
            param="response_format",
        )
    with tempfile.TemporaryDirectory(prefix="vf_mp3_") as td:
        mp3_path = Path(td) / "speech.mp3"
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-q:a", "2", str(mp3_path)],
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0 or not mp3_path.exists():
            stderr = proc.stderr.decode("utf-8", errors="ignore")[-400:]
            raise OpenAIAPIError(
                502,
                f"Audio transcoding to mp3 failed: {stderr}",
                error_type="server_error",
                code="audio_transcode_failed",
            )
        return mp3_path.read_bytes()


def _parse_bool_form(val: Any, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _parse_optional_int(val: Any, *, field_name: str) -> Optional[int]:
    if val is None or str(val).strip() == "":
        return None
    try:
        return int(str(val).strip())
    except ValueError as exc:
        raise OpenAIAPIError(400, f"Invalid integer for '{field_name}': {val}", param=field_name) from exc


def _parse_optional_float(val: Any, *, field_name: str) -> Optional[float]:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(str(val).strip())
    except ValueError as exc:
        raise OpenAIAPIError(400, f"Invalid number for '{field_name}': {val}", param=field_name) from exc


def _ensure_compat_access(principal: AuthPrincipal, scope: str, model_id: Optional[str] = None) -> None:
    if not principal.has_scope(scope):
        raise OpenAIAPIError(
            status.HTTP_403_FORBIDDEN,
            f"API key lacks required scope '{scope}'",
            error_type="permission_error",
            code="insufficient_scope",
        )
    if model_id is not None and not principal.can_use_model(model_id):
        raise OpenAIAPIError(
            status.HTTP_403_FORBIDDEN,
            f"API key is not permitted to use model '{model_id}'",
            error_type="permission_error",
            code="model_not_allowed",
            param="model",
        )


def _available_models(cfg: Settings) -> List[Dict[str, Any]]:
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
            _add("tts-1-hd", pool_name)

    return data


def _signed_url(request: Request, cfg: Settings, asset_id: Optional[str]) -> Optional[str]:
    if not asset_id:
        return None
    base_url = extract_request_base_url(request, cfg)
    return cfg.build_signed_asset_url(asset_id, base_url=base_url)


def _video_status_payload(task: Dict[str, Any], cfg: Settings, request: Request) -> Dict[str, Any]:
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
    content_url: Optional[str] = None
    if out_id:
        base_url = extract_request_base_url(request, cfg)
        content_url = f"{base_url}/v1/videos/{task['task_id']}/content" if base_url else f"/v1/videos/{task['task_id']}/content"
    return {
        "id": task["task_id"],
        "object": "video",
        "model": task.get("model_id"),
        "status": status_map.get(raw_status, raw_status),
        "progress": progress,
        "created_at": int(task.get("created_at") or time.time()),
        "completed_at": int(task["finished_at"]) if task.get("finished_at") else None,
        "video_url": _signed_url(request, cfg, out_id),
        "content_url": content_url,
        "contact_sheet_url": _signed_url(request, cfg, cs_id),
        "output_asset_id": out_id,
        "infer_sec": task.get("infer_sec"),
        "peak_vram_gb": task.get("peak_vram_gb"),
        "cache_hit": bool(task.get("cache_hit", False)),
        "error": {"message": task["error"]} if task.get("error") else None,
    }


def _encode_asr_header(extra_outputs: Dict[str, Any]) -> Optional[str]:
    if not extra_outputs:
        return None
    payload: Dict[str, Any] = {}
    for key in ("timestamps", "word_timestamps", "segments", "duration_sec", "asr_text"):
        if extra_outputs.get(key) is not None:
            payload[key] = extra_outputs[key]
    if not payload:
        return None
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    encoded = base64.b64encode(raw).decode("ascii")
    if len(encoded) > 4096:
        return None
    return encoded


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
            raise OpenAIAPIError(
                500,
                f"Task batch '{batch_id}' vanished while waiting",
                error_type="server_error",
                code="batch_missing",
            )
        if data["status"] in {"completed", "partial_failed", "canceled"}:
            return data
        if time.monotonic() >= deadline:
            raise OpenAIAPIError(
                status.HTTP_504_GATEWAY_TIMEOUT,
                f"Task batch '{batch_id}' timed out after {timeout_sec:.0f}s",
                error_type="server_error",
                code="timeout",
            )
        await asyncio.sleep(poll_interval)


def _list_accessible_projects(scheduler: FairScheduler, principal: AuthPrincipal) -> Optional[List[str]]:
    if principal.role == "admin" or principal.allowed_projects is None or "*" in principal.allowed_projects:
        return None
    active = sorted(scheduler.redis.smembers("projects:active"))
    return [pid for pid in active if _can_access_compat_project(principal, pid)]


def build_external_openapi_schema(app: FastAPI) -> Dict[str, Any]:
    """Return a filtered OpenAPI document exposing only OpenAI-compatible client routes."""
    full = app.openapi()
    filtered_paths = {
        path: spec
        for path, spec in full.get("paths", {}).items()
        if any(path == p or path.startswith(p) for p in _EXTERNAL_OPENAPI_PREFIXES)
    }
    return {
        "openapi": full.get("openapi", "3.1.0"),
        "info": {
            "title": "VideoFlow OpenAI-Compatible API",
            "version": full.get("info", {}).get("version", "1.0.0"),
            "description": "External OpenAI-compatible endpoints served behind New API / Nginx reverse proxy.",
        },
        "paths": filtered_paths,
        "components": full.get("components", {}),
    }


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
    # GET /v1/models  |  GET /v1/models/{model_id}
    # ------------------------------------------------------------------

    @router.get("/v1/models")
    def list_models(principal: AuthPrincipal = Depends(require_auth)) -> Dict[str, Any]:
        _ensure_compat_access(principal, "models:read")
        models = [m for m in _available_models(cfg) if principal.can_use_model(m["id"]) or principal.can_use_model(_canonical_model(m["id"]))]
        return {"object": "list", "data": models}

    @router.get("/v1/models/{model_id}")
    def get_model(model_id: str, principal: AuthPrincipal = Depends(require_auth)) -> Dict[str, Any]:
        _ensure_compat_access(principal, "models:read")
        models = _available_models(cfg)
        for item in models:
            if item["id"] == model_id:
                return item
        canonical = _canonical_model(model_id)
        for item in models:
            if item["id"] == canonical:
                return {**item, "id": model_id, "root": canonical}
        raise OpenAIAPIError(
            status.HTTP_404_NOT_FOUND,
            f"Model '{model_id}' not found or has no GPU cards under active profile '{cfg.active_profile}'",
            error_type="invalid_request_error",
            code="model_not_found",
            param="model",
        )

    # ------------------------------------------------------------------
    # POST /v1/images/generations
    # ------------------------------------------------------------------

    @router.post("/v1/images/generations")
    async def images_generations(
        req: OpenAIImageGenerationRequest,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> JSONResponse:
        project_id = _resolve_project_id(request, principal, body_user=req.user)
        source_ip = extract_client_ip(request, cfg)
        model_id = _canonical_model(req.model)
        _ensure_compat_access(principal, "images:write", model_id)
        if req.response_format not in {"b64_json", "url"}:
            raise OpenAIAPIError(
                400,
                f"Invalid response_format '{req.response_format}', expected 'b64_json' or 'url'",
                param="response_format",
            )
        try:
            w, h = _parse_size(req.size, default=(1024, 1024), align=8)
        except ValueError as exc:
            raise OpenAIAPIError(400, str(exc), param="size") from exc

        tasks: List[Dict[str, Any]] = []
        for i in range(req.n):
            params: Dict[str, Any] = {"width": w, "height": h}
            if req.steps is not None:
                params["steps"] = req.steps
            if req.cfg is not None:
                params["cfg"] = req.cfg
            meta: Dict[str, Any] = {"api": "openai_images_generations"}
            if req.quality:
                meta["quality"] = req.quality
            if req.style:
                meta["style"] = req.style
            if req.user:
                meta["user"] = req.user
            tasks.append(
                {
                    "task_type": "gen_image",
                    "model_id": model_id,
                    "prompt": req.prompt,
                    "negative_prompt": req.negative_prompt,
                    "params": params,
                    "seed": (req.seed + i) if req.seed is not None else None,
                    "meta": meta,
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
            raise OpenAIAPIError(400, str(exc), code="invalid_model_or_route", param="model") from exc

        batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
        items: List[Dict[str, Any]] = []
        for t in batch["tasks"]:
            if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
                raise OpenAIAPIError(
                    502,
                    f"Image generation failed ({t['task_id']}): {t.get('error') or t['status']}",
                    error_type="server_error",
                    code="image_generation_failed",
                )
            out_id = t["output_asset_id"]
            if req.response_format == "url":
                items.append({"url": _signed_url(request, cfg, out_id), "revised_prompt": req.prompt})
            else:
                resolved = storage.resolve_asset(out_id)
                if resolved is None:
                    raise OpenAIAPIError(500, f"Generated asset missing: {out_id}", error_type="server_error")
                raw = await asyncio.to_thread(resolved[0].read_bytes)
                items.append({"b64_json": base64.b64encode(raw).decode("ascii"), "revised_prompt": req.prompt})

        headers = {
            "X-VF-Batch-Id": sub["batch_id"],
            "X-VF-Task-Id": sub["task_ids"][0] if sub["task_ids"] else "",
            "X-VF-Cache-Hit": "1" if sub.get("cache_hit_count", 0) == len(tasks) else "0",
        }
        return JSONResponse(content={"created": int(time.time()), "data": items}, headers=headers)

    # ------------------------------------------------------------------
    # POST /v1/images/edits  (multipart/form-data OR application/json)
    # ------------------------------------------------------------------

    @router.post("/v1/images/edits")
    async def images_edits(
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> JSONResponse:
        content_type = request.headers.get("content-type", "").lower()
        input_asset_ids: List[str] = []
        user_val: Optional[str] = None
        enable_cutout = True
        use_cache = True
        n = 1
        seed: Optional[int] = None
        steps: Optional[int] = None
        cfg_val: Optional[float] = None
        negative_prompt = ""
        response_format = "b64_json"
        size = "1024x1024"
        model = "qwen-image-edit"
        prompt = ""

        if "application/json" in content_type:
            body = await request.json()
            prompt = str(body.get("prompt") or "").strip()
            model = str(body.get("model") or model)
            size = str(body.get("size") or size)
            response_format = str(body.get("response_format") or response_format)
            negative_prompt = str(body.get("negative_prompt") or "")
            enable_cutout = _parse_bool_form(body.get("enable_cutout"), default=True)
            use_cache = _parse_bool_form(body.get("use_cache"), default=True)
            user_val = body.get("user")
            n = int(body.get("n") or 1)
            seed = _parse_optional_int(body.get("seed"), field_name="seed")
            steps = _parse_optional_int(body.get("steps"), field_name="steps")
            cfg_val = _parse_optional_float(body.get("cfg"), field_name="cfg")

            if body.get("image_asset_id"):
                aid = str(body["image_asset_id"]).strip()
                if not storage.asset_exists(aid):
                    raise OpenAIAPIError(400, f"image_asset_id not found: {aid}", param="image_asset_id")
                input_asset_ids.append(aid)
            elif body.get("image_base64") or body.get("image"):
                raw_b64 = str(body.get("image_base64") or body.get("image"))
                try:
                    raw, ext = _decode_data_url_or_b64(raw_b64)
                except Exception as exc:
                    raise OpenAIAPIError(400, f"Invalid base64 image: {exc}", param="image_base64") from exc
                saved = storage.save_bytes(raw, ext, original_name=f"edit_in.{ext}")
                input_asset_ids.append(saved["asset_id"])
            else:
                raise OpenAIAPIError(
                    400,
                    "Missing input image (provide image_base64 or image_asset_id)",
                    param="image_base64",
                )
        else:
            form = await request.form()
            prompt = str(form.get("prompt") or "").strip()
            model = str(form.get("model") or model)
            size = str(form.get("size") or size)
            response_format = str(form.get("response_format") or response_format)
            negative_prompt = str(form.get("negative_prompt") or "")
            enable_cutout = _parse_bool_form(form.get("enable_cutout"), default=True)
            use_cache = _parse_bool_form(form.get("use_cache"), default=True)
            user_val = str(form.get("user")).strip() if form.get("user") else None
            n = int(_parse_optional_int(form.get("n"), field_name="n") or 1)
            seed = _parse_optional_int(form.get("seed"), field_name="seed")
            steps = _parse_optional_int(form.get("steps"), field_name="steps")
            cfg_val = _parse_optional_float(form.get("cfg"), field_name="cfg")

            upload = form.get("image")
            if upload is None:
                uploads = form.getlist("image[]")
                upload = uploads[0] if uploads else None
            if upload is None or not hasattr(upload, "read"):
                raise OpenAIAPIError(400, "Missing multipart file field 'image'", param="image")
            try:
                in_meta = await storage.save_upload(upload)  # type: ignore[arg-type]
            except OverflowError as exc:
                raise OpenAIAPIError(413, str(exc), code="file_too_large", param="image") from exc
            input_asset_ids.append(in_meta["asset_id"])

            mask_upload = form.get("mask")
            if mask_upload is not None and hasattr(mask_upload, "read"):
                try:
                    mask_meta = await storage.save_upload(mask_upload)  # type: ignore[arg-type]
                except OverflowError as exc:
                    raise OpenAIAPIError(413, str(exc), code="file_too_large", param="mask") from exc
                input_asset_ids.append(mask_meta["asset_id"])

        if not prompt:
            raise OpenAIAPIError(400, "Field 'prompt' is required", param="prompt")
        if n < 1 or n > 8:
            raise OpenAIAPIError(400, "Field 'n' must be between 1 and 8", param="n")
        if response_format not in {"b64_json", "url"}:
            raise OpenAIAPIError(
                400,
                f"Invalid response_format '{response_format}', expected 'b64_json' or 'url'",
                param="response_format",
            )

        project_id = _resolve_project_id(request, principal, body_user=user_val)
        source_ip = extract_client_ip(request, cfg)
        model_id = _canonical_model(model)
        _ensure_compat_access(principal, "images:write", model_id)
        try:
            w, h = _parse_size(size, default=(1024, 1024), align=8)
        except ValueError as exc:
            raise OpenAIAPIError(400, str(exc), param="size") from exc

        tasks: List[Dict[str, Any]] = []
        for i in range(n):
            params: Dict[str, Any] = {"width": w, "height": h, "enable_cutout": enable_cutout}
            if steps is not None:
                params["steps"] = steps
            if cfg_val is not None:
                params["cfg"] = cfg_val
            meta: Dict[str, Any] = {"api": "openai_images_edits"}
            if user_val:
                meta["user"] = user_val
            tasks.append(
                {
                    "task_type": "edit_image",
                    "model_id": model_id,
                    "input_asset_ids": input_asset_ids,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "params": params,
                    "seed": (seed + i) if seed is not None else None,
                    "meta": meta,
                }
            )

        try:
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=use_cache,
                tasks=tasks,
                owner=principal.user,
                source_ip=source_ip,
            )
        except ValueError as exc:
            raise OpenAIAPIError(400, str(exc), code="invalid_model_or_route", param="model") from exc

        batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
        items: List[Dict[str, Any]] = []
        for t in batch["tasks"]:
            if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
                raise OpenAIAPIError(
                    502,
                    f"Image edit failed ({t['task_id']}): {t.get('error') or t['status']}",
                    error_type="server_error",
                    code="image_edit_failed",
                )
            out_id = t["output_asset_id"]
            if response_format == "url":
                items.append({"url": _signed_url(request, cfg, out_id)})
            else:
                resolved = storage.resolve_asset(out_id)
                if resolved is None:
                    raise OpenAIAPIError(500, f"Generated asset missing: {out_id}", error_type="server_error")
                raw = await asyncio.to_thread(resolved[0].read_bytes)
                items.append({"b64_json": base64.b64encode(raw).decode("ascii")})

        headers = {
            "X-VF-Batch-Id": sub["batch_id"],
            "X-VF-Task-Id": sub["task_ids"][0] if sub["task_ids"] else "",
        }
        return JSONResponse(content={"created": int(time.time()), "data": items}, headers=headers)

    # ------------------------------------------------------------------
    # POST /v1/audio/speech
    # ------------------------------------------------------------------

    @router.post("/v1/audio/speech")
    async def audio_speech(
        req: OpenAISpeechRequest,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Response:
        fmt = (req.response_format or "wav").strip().lower()
        if fmt not in {"wav", "mp3"}:
            raise OpenAIAPIError(
                400,
                f"Unsupported response_format '{req.response_format}', expected 'wav' or 'mp3'",
                code="unsupported_format",
                param="response_format",
            )

        project_id = _resolve_project_id(request, principal, body_user=req.user)
        source_ip = extract_client_ip(request, cfg)
        model_id = _canonical_model(req.model)
        _ensure_compat_access(principal, "audio:write", model_id)
        instruct = req.instructions or req.instruct or ""

        meta: Dict[str, Any] = {"api": "openai_audio_speech"}
        if req.user:
            meta["user"] = req.user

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
                            "instruct": instruct,
                            "language": req.language,
                        },
                        "meta": meta,
                    }
                ],
                owner=principal.user,
                source_ip=source_ip,
            )
        except ValueError as exc:
            raise OpenAIAPIError(400, str(exc), code="invalid_model_or_route", param="model") from exc

        batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
        t = batch["tasks"][0]
        if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
            raise OpenAIAPIError(
                502,
                f"Audio generation failed ({t['task_id']}): {t.get('error') or t['status']}",
                error_type="server_error",
                code="audio_generation_failed",
            )
        resolved = storage.resolve_asset(t["output_asset_id"])
        if resolved is None:
            raise OpenAIAPIError(500, "Generated WAV missing", error_type="server_error")

        if fmt == "mp3":
            audio_bytes = await asyncio.to_thread(_transcode_wav_to_mp3, resolved[0])
            media_type = "audio/mpeg"
            filename = "speech.mp3"
        else:
            audio_bytes = await asyncio.to_thread(resolved[0].read_bytes)
            media_type = "audio/wav"
            filename = "speech.wav"

        headers: Dict[str, str] = {
            "Content-Disposition": f'inline; filename="{filename}"',
            "X-VF-Task-Id": t["task_id"],
            "X-VF-Cache-Hit": "1" if t.get("cache_hit") else "0",
        }
        asr_hdr = _encode_asr_header(t.get("extra_outputs") or {})
        if asr_hdr:
            headers["X-VF-ASR-Timestamps"] = asr_hdr

        return Response(content=audio_bytes, media_type=media_type, headers=headers)

    # ------------------------------------------------------------------
    # POST /v1/videos | GET /v1/videos | GET/DELETE /v1/videos/{id} | /content
    # ------------------------------------------------------------------

    @router.post("/v1/videos")
    async def create_video(
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        content_type = request.headers.get("content-type", "").lower()
        input_ids: List[str] = []
        user_val: Optional[str] = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            prompt = str(form.get("prompt") or "").strip()
            if not prompt:
                raise OpenAIAPIError(400, "Field 'prompt' is required", param="prompt")
            model = str(form.get("model") or "wan22")
            negative_prompt = str(form.get("negative_prompt") or "")
            size = str(form.get("size") or "720x1280")
            seconds = _parse_optional_float(form.get("seconds"), field_name="seconds") or 4.0
            fps = _parse_optional_int(form.get("fps"), field_name="fps") or 16
            steps = _parse_optional_int(form.get("steps"), field_name="steps")
            cfg_val = _parse_optional_float(form.get("cfg"), field_name="cfg")
            mode = str(form.get("mode") or "final")
            seed = _parse_optional_int(form.get("seed"), field_name="seed")
            user_val = str(form.get("user")).strip() if form.get("user") else None
            use_cache = _parse_bool_form(form.get("use_cache"), default=True)

            ref_file = form.get("input_reference") or form.get("image")
            if ref_file is not None and hasattr(ref_file, "read"):
                try:
                    saved = await storage.save_upload(ref_file)  # type: ignore[arg-type]
                except OverflowError as exc:
                    raise OpenAIAPIError(413, str(exc), code="file_too_large", param="input_reference") from exc
                input_ids.append(saved["asset_id"])
            elif form.get("image_asset_id"):
                aid = str(form.get("image_asset_id")).strip()
                if not storage.asset_exists(aid):
                    raise OpenAIAPIError(400, f"image_asset_id not found: {aid}", param="image_asset_id")
                input_ids.append(aid)
        else:
            raw_body = await request.json()
            try:
                req = OpenAIVideoCreateRequest.model_validate(raw_body)
            except Exception as exc:
                raise OpenAIAPIError(400, str(exc)) from exc
            prompt = req.prompt
            model = req.model
            negative_prompt = req.negative_prompt
            size = req.size
            seconds = req.seconds
            fps = req.fps
            steps = req.steps
            cfg_val = req.cfg
            mode = req.mode
            seed = req.seed
            user_val = req.user
            use_cache = req.use_cache

            if req.image_asset_id:
                if not storage.asset_exists(req.image_asset_id):
                    raise OpenAIAPIError(
                        400,
                        f"image_asset_id not found: {req.image_asset_id}",
                        param="image_asset_id",
                    )
                input_ids.append(req.image_asset_id)
            elif req.image_base64 or req.input_reference:
                try:
                    raw, ext = _decode_data_url_or_b64(req.image_base64 or req.input_reference or "")
                except Exception as exc:
                    raise OpenAIAPIError(400, f"Invalid image_base64: {exc}", param="image_base64") from exc
                saved = storage.save_bytes(raw, ext, original_name=f"ref.{ext}")
                input_ids.append(saved["asset_id"])

        if seconds <= 0 or seconds > 5.0:
            raise OpenAIAPIError(400, "Field 'seconds' must be in (0, 5]", param="seconds")
        if fps < 8 or fps > 30:
            raise OpenAIAPIError(400, "Field 'fps' must be between 8 and 30", param="fps")

        project_id = _resolve_project_id(request, principal, body_user=user_val)
        source_ip = extract_client_ip(request, cfg)
        model_id = _canonical_model(model)
        _ensure_compat_access(principal, "videos:write", model_id)
        try:
            w, h = _parse_size(size, default=(720, 1280), align=16)
        except ValueError as exc:
            raise OpenAIAPIError(400, str(exc), param="size") from exc

        if mode == "draft" and not os.getenv("VF_WAN22_LORA_PATH", "").strip():
            # Respect Wan2.2 guard: default to final when Lightning LoRA is not configured.
            mode = "final"

        num_frames = int(round(fps * seconds)) + 1
        params: Dict[str, Any] = {
            "mode": mode,
            "width": w,
            "height": h,
            "fps": fps,
            "duration_sec": seconds,
            "num_frames": num_frames,
        }
        if steps is not None:
            params["steps"] = steps
        if cfg_val is not None:
            params["cfg"] = cfg_val

        meta: Dict[str, Any] = {"api": "openai_videos"}
        if user_val:
            meta["user"] = user_val

        try:
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=use_cache,
                tasks=[
                    {
                        "task_type": "i2v",
                        "model_id": model_id,
                        "input_asset_ids": input_ids,
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "params": params,
                        "seed": seed,
                        "meta": meta,
                    }
                ],
                owner=principal.user,
                source_ip=source_ip,
            )
        except ValueError as exc:
            raise OpenAIAPIError(400, str(exc), code="invalid_model_or_route", param="model") from exc

        task = scheduler.get_task(sub["task_ids"][0])
        if task is None:
            raise OpenAIAPIError(500, "Created task vanished", error_type="server_error")
        return _video_status_payload(task, cfg, request)

    @router.get("/v1/videos")
    def list_videos(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
        order: str = Query(default="desc", pattern="^(asc|desc)$"),
        status_filter: Optional[str] = Query(default=None, alias="status"),
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        _ensure_compat_access(principal, "videos:read")
        explicit_proj = request.headers.get("x-vf-project-id", "").strip()
        if explicit_proj:
            _ensure_compat_project_permission(principal, explicit_proj)
            project_ids: Optional[List[str]] = [explicit_proj]
        else:
            project_ids = _list_accessible_projects(scheduler, principal)

        # Fetch a slightly larger slice when filtering by mapped OpenAI status.
        tasks = scheduler.list_tasks(
            project_ids=project_ids,
            task_types=_VIDEO_TASK_TYPES,
            limit=limit * 2 if status_filter else limit + 1,
            order=order,
        )
        items = [_video_status_payload(t, cfg, request) for t in tasks]
        if status_filter:
            items = [it for it in items if it["status"] == status_filter]
        has_more = len(items) > limit
        items = items[:limit]
        return {
            "object": "list",
            "data": items,
            "first_id": items[0]["id"] if items else None,
            "last_id": items[-1]["id"] if items else None,
            "has_more": has_more,
        }

    @router.get("/v1/videos/{video_id}")
    def get_video(
        video_id: str,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        _ensure_compat_access(principal, "videos:read")
        task = scheduler.get_task(video_id)
        if task is None:
            raise OpenAIAPIError(404, "Video task not found", code="video_not_found")
        _ensure_compat_project_permission(principal, task["project_id"])
        return _video_status_payload(task, cfg, request)

    @router.delete("/v1/videos/{video_id}")
    def delete_video(
        video_id: str,
        principal: AuthPrincipal = Depends(require_auth),
    ) -> Dict[str, Any]:
        _ensure_compat_access(principal, "videos:write")
        task = scheduler.get_task(video_id)
        if task is None:
            raise OpenAIAPIError(404, "Video task not found", code="video_not_found")
        _ensure_compat_project_permission(principal, task["project_id"])
        canceled = scheduler.cancel_task(video_id)
        if not canceled:
            raise OpenAIAPIError(
                status.HTTP_409_CONFLICT,
                f"Cannot cancel video in status '{task.get('status')}'",
                error_type="invalid_request_error",
                code="video_not_cancelable",
            )
        return {
            "id": video_id,
            "object": "video.deleted",
            "deleted": True,
            "status": "canceled",
        }

    @router.get("/v1/videos/{video_id}/content")
    def get_video_content(
        video_id: str,
        request: Request,
        exp: Optional[int] = Query(default=None),
        sig: Optional[str] = Query(default=None),
    ) -> StreamingResponse:
        task = scheduler.get_task(video_id)
        if task is None:
            raise OpenAIAPIError(404, "Video task not found", code="video_not_found")
        out_id = task.get("output_asset_id")
        if exp is not None or sig is not None:
            if exp is None or sig is None or not out_id or not cfg.verify_asset_signature(out_id, exp, sig):
                raise OpenAIAPIError(
                    401,
                    "Invalid or expired video URL signature",
                    error_type="authentication_error",
                    code="invalid_signature",
                )
        else:
            principal = authenticate_request(request, cfg)
            _ensure_compat_project_permission(principal, task["project_id"])

        if task.get("status") != TaskStatus.SUCCEEDED.value or not out_id:
            raise OpenAIAPIError(
                409,
                f"Video not ready (status={task.get('status')})",
                error_type="invalid_request_error",
                code="video_not_ready",
            )
        resolved = storage.resolve_asset(out_id)
        if resolved is None:
            raise OpenAIAPIError(404, "Video artifact missing", code="asset_missing")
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
                raise OpenAIAPIError(
                    status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                    str(exc),
                    code="range_not_satisfiable",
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
