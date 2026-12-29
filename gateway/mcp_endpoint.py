"""Streamable HTTP MCP (Model Context Protocol) endpoint mounted at ``/mcp``.

Designed to sit behind the dual-LAN New API Nginx reverse proxy so agents on BOTH
10.x and 192.x subnets can invoke VideoFlow tools using a scoped Bearer API key.

Implements MCP JSON-RPC 2.0 (protocolVersion ``2025-03-26``) with zero extra deps:
  - initialize
  - notifications/initialized
  - ping
  - tools/list   (filtered by caller scopes & active GPU profile)
  - tools/call
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request, Response, status
from fastapi.responses import JSONResponse

from .auth import (
    AuthPrincipal,
    authenticate_request,
    ensure_scope,
    extract_client_ip,
    extract_request_base_url,
)
from .compat_openai import (
    _VIDEO_TASK_TYPES,
    _available_models,
    _canonical_model,
    _decode_data_url_or_b64,
    _ensure_compat_project_permission,
    _list_accessible_projects,
    _parse_size,
    _resolve_project_id,
    _video_status_payload,
    _wait_for_batch,
)
from .config import Settings
from .scheduler import FairScheduler
from .schemas import Priority, TaskStatus
from .storage import AssetStorage

MCP_PROTOCOL_VERSION = "2025-03-26"


def _tool_definitions(principal: AuthPrincipal) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []

    if principal.has_scope("models:read"):
        tools.append(
            {
                "name": "list_models",
                "description": "List active image, editing, TTS audio, and video models currently backed by GPU cards.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            }
        )

    if principal.has_scope("images:write"):
        tools.append(
            {
                "name": "generate_image",
                "description": "Generate one or more images via Qwen-Image and return short-lived signed download URLs.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "Image generation prompt."},
                        "model": {"type": "string", "default": "qwen-image"},
                        "size": {"type": "string", "default": "1024x1024", "description": "WIDTHxHEIGHT, e.g. 1024x1024."},
                        "n": {"type": "integer", "default": 1, "minimum": 1, "maximum": 4},
                        "negative_prompt": {"type": "string", "default": ""},
                        "seed": {"type": "integer"},
                    },
                    "required": ["prompt"],
                },
            }
        )
        tools.append(
            {
                "name": "edit_image",
                "description": "Cutout/relight/edit an image via BiRefNet + Qwen-Image-Edit. Provide image_base64 or image_asset_id.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "image_base64": {"type": "string", "description": "Base64 string or data URL."},
                        "image_asset_id": {"type": "string", "description": "Previously uploaded SHA256 asset ID."},
                        "model": {"type": "string", "default": "qwen-image-edit"},
                        "size": {"type": "string", "default": "1024x1024"},
                        "enable_cutout": {"type": "boolean", "default": True},
                        "seed": {"type": "integer"},
                    },
                    "required": ["prompt"],
                },
            }
        )

    if principal.has_scope("audio:write"):
        tools.append(
            {
                "name": "generate_speech",
                "description": "Synthesize speech (Qwen3-TTS) and return a short-lived signed WAV download URL plus ASR metadata when available.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "input": {"type": "string", "description": "Text narration to synthesize."},
                        "model": {"type": "string", "default": "qwen3-tts"},
                        "voice": {"type": "string", "default": "vivian"},
                        "language": {"type": "string", "default": "Chinese"},
                        "speed": {"type": "number", "default": 1.0},
                        "instructions": {"type": "string", "default": ""},
                    },
                    "required": ["input"],
                },
            }
        )

    if principal.has_scope("videos:write"):
        tools.append(
            {
                "name": "create_video",
                "description": "Submit an async image-to-video task (Wan2.2). Poll with get_video_status.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "model": {"type": "string", "default": "wan22"},
                        "size": {"type": "string", "default": "720x1280"},
                        "seconds": {"type": "number", "default": 4.0},
                        "fps": {"type": "integer", "default": 16},
                        "image_base64": {"type": "string"},
                        "image_asset_id": {"type": "string"},
                        "seed": {"type": "integer"},
                    },
                    "required": ["prompt"],
                },
            }
        )
        tools.append(
            {
                "name": "cancel_video",
                "description": "Cancel a queued video generation task.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"video_id": {"type": "string"}},
                    "required": ["video_id"],
                },
            }
        )

    if principal.has_scope("videos:read"):
        tools.append(
            {
                "name": "get_video_status",
                "description": "Query status and signed download URLs for a video task.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"video_id": {"type": "string"}},
                    "required": ["video_id"],
                },
            }
        )
        tools.append(
            {
                "name": "list_videos",
                "description": "List recent video tasks accessible by this API key.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100}},
                },
            }
        )

    return tools


def _rpc_ok(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_text(payload: Any, *, is_error: bool = False) -> Dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "isError": is_error,
    }


def create_mcp_router(
    cfg: Settings,
    storage: AssetStorage,
    scheduler: FairScheduler,
) -> APIRouter:
    router = APIRouter(tags=["mcp"])
    wait_timeout = float(os.getenv("VF_OPENAI_WAIT_TIMEOUT_SEC", "300"))

    async def _dispatch_tool(
        name: str,
        args: Dict[str, Any],
        request: Request,
        principal: AuthPrincipal,
    ) -> Dict[str, Any]:
        base_url = extract_request_base_url(request, cfg)
        source_ip = extract_client_ip(request, cfg)

        if name == "list_models":
            if not principal.has_scope("models:read"):
                return _tool_text({"error": "Missing scope 'models:read'"}, is_error=True)
            models = [
                m
                for m in _available_models(cfg)
                if principal.can_use_model(m["id"]) or principal.can_use_model(_canonical_model(m["id"]))
            ]
            return _tool_text({"models": models})

        if name == "generate_image":
            if not principal.has_scope("images:write"):
                return _tool_text({"error": "Missing scope 'images:write'"}, is_error=True)
            prompt = str(args.get("prompt") or "").strip()
            if not prompt:
                return _tool_text({"error": "prompt is required"}, is_error=True)
            model_id = _canonical_model(str(args.get("model") or "qwen-image"))
            if not principal.can_use_model(model_id):
                return _tool_text({"error": f"Model '{model_id}' not allowed for this key"}, is_error=True)
            w, h = _parse_size(str(args.get("size") or "1024x1024"), default=(1024, 1024), align=8)
            n = max(1, min(int(args.get("n") or 1), 4))
            seed = args.get("seed")
            project_id = _resolve_project_id(request, principal)
            tasks = [
                {
                    "task_type": "gen_image",
                    "model_id": model_id,
                    "prompt": prompt,
                    "negative_prompt": str(args.get("negative_prompt") or ""),
                    "params": {"width": w, "height": h},
                    "seed": (int(seed) + i) if seed is not None else None,
                    "meta": {"api": "mcp_generate_image"},
                }
                for i in range(n)
            ]
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=True,
                tasks=tasks,
                owner=principal.user,
                source_ip=source_ip,
            )
            batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
            images = []
            for t in batch["tasks"]:
                if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
                    return _tool_text({"error": t.get("error") or t["status"], "task_id": t["task_id"]}, is_error=True)
                oid = t["output_asset_id"]
                images.append(
                    {
                        "task_id": t["task_id"],
                        "asset_id": oid,
                        "url": cfg.build_signed_asset_url(oid, base_url=base_url),
                        "cache_hit": bool(t.get("cache_hit", False)),
                    }
                )
            return _tool_text({"batch_id": sub["batch_id"], "images": images})

        if name == "edit_image":
            if not principal.has_scope("images:write"):
                return _tool_text({"error": "Missing scope 'images:write'"}, is_error=True)
            prompt = str(args.get("prompt") or "").strip()
            if not prompt:
                return _tool_text({"error": "prompt is required"}, is_error=True)
            model_id = _canonical_model(str(args.get("model") or "qwen-image-edit"))
            if not principal.can_use_model(model_id):
                return _tool_text({"error": f"Model '{model_id}' not allowed for this key"}, is_error=True)
            if args.get("image_asset_id"):
                aid = str(args["image_asset_id"]).strip()
                if not storage.asset_exists(aid):
                    return _tool_text({"error": f"image_asset_id not found: {aid}"}, is_error=True)
                input_ids = [aid]
            elif args.get("image_base64"):
                raw, ext = _decode_data_url_or_b64(str(args["image_base64"]))
                saved = storage.save_bytes(raw, ext, original_name=f"mcp_edit.{ext}")
                input_ids = [saved["asset_id"]]
            else:
                return _tool_text({"error": "Provide image_base64 or image_asset_id"}, is_error=True)
            w, h = _parse_size(str(args.get("size") or "1024x1024"), default=(1024, 1024), align=8)
            project_id = _resolve_project_id(request, principal)
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=True,
                tasks=[
                    {
                        "task_type": "edit_image",
                        "model_id": model_id,
                        "input_asset_ids": input_ids,
                        "prompt": prompt,
                        "params": {"width": w, "height": h, "enable_cutout": bool(args.get("enable_cutout", True))},
                        "seed": int(args["seed"]) if args.get("seed") is not None else None,
                        "meta": {"api": "mcp_edit_image"},
                    }
                ],
                owner=principal.user,
                source_ip=source_ip,
            )
            batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
            t = batch["tasks"][0]
            if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
                return _tool_text({"error": t.get("error") or t["status"], "task_id": t["task_id"]}, is_error=True)
            oid = t["output_asset_id"]
            return _tool_text(
                {
                    "task_id": t["task_id"],
                    "asset_id": oid,
                    "url": cfg.build_signed_asset_url(oid, base_url=base_url),
                }
            )

        if name == "generate_speech":
            if not principal.has_scope("audio:write"):
                return _tool_text({"error": "Missing scope 'audio:write'"}, is_error=True)
            text = str(args.get("input") or "").strip()
            if not text:
                return _tool_text({"error": "input is required"}, is_error=True)
            model_id = _canonical_model(str(args.get("model") or "qwen3-tts"))
            if not principal.can_use_model(model_id):
                return _tool_text({"error": f"Model '{model_id}' not allowed for this key"}, is_error=True)
            project_id = _resolve_project_id(request, principal)
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=True,
                tasks=[
                    {
                        "task_type": "gen_audio",
                        "model_id": model_id,
                        "prompt": text,
                        "params": {
                            "voice": str(args.get("voice") or "vivian"),
                            "speed": float(args.get("speed") or 1.0),
                            "instruct": str(args.get("instructions") or ""),
                            "language": str(args.get("language") or "Chinese"),
                        },
                        "meta": {"api": "mcp_generate_speech"},
                    }
                ],
                owner=principal.user,
                source_ip=source_ip,
            )
            batch = await _wait_for_batch(scheduler, sub["batch_id"], timeout_sec=wait_timeout)
            t = batch["tasks"][0]
            if t["status"] != TaskStatus.SUCCEEDED.value or not t.get("output_asset_id"):
                return _tool_text({"error": t.get("error") or t["status"], "task_id": t["task_id"]}, is_error=True)
            oid = t["output_asset_id"]
            return _tool_text(
                {
                    "task_id": t["task_id"],
                    "asset_id": oid,
                    "url": cfg.build_signed_asset_url(oid, base_url=base_url),
                    "extra_outputs": t.get("extra_outputs") or {},
                }
            )

        if name == "create_video":
            if not principal.has_scope("videos:write"):
                return _tool_text({"error": "Missing scope 'videos:write'"}, is_error=True)
            prompt = str(args.get("prompt") or "").strip()
            if not prompt:
                return _tool_text({"error": "prompt is required"}, is_error=True)
            model_id = _canonical_model(str(args.get("model") or "wan22"))
            if not principal.can_use_model(model_id):
                return _tool_text({"error": f"Model '{model_id}' not allowed for this key"}, is_error=True)
            input_ids: List[str] = []
            if args.get("image_asset_id"):
                aid = str(args["image_asset_id"]).strip()
                if not storage.asset_exists(aid):
                    return _tool_text({"error": f"image_asset_id not found: {aid}"}, is_error=True)
                input_ids.append(aid)
            elif args.get("image_base64"):
                raw, ext = _decode_data_url_or_b64(str(args["image_base64"]))
                saved = storage.save_bytes(raw, ext, original_name=f"mcp_vid_ref.{ext}")
                input_ids.append(saved["asset_id"])
            w, h = _parse_size(str(args.get("size") or "720x1280"), default=(720, 1280), align=16)
            seconds = float(args.get("seconds") or 4.0)
            fps = int(args.get("fps") or 16)
            project_id = _resolve_project_id(request, principal)
            sub = scheduler.submit_batch(
                project_id=project_id,
                priority=Priority.P1,
                use_cache=True,
                tasks=[
                    {
                        "task_type": "i2v",
                        "model_id": model_id,
                        "input_asset_ids": input_ids,
                        "prompt": prompt,
                        "params": {
                            "mode": "final",
                            "width": w,
                            "height": h,
                            "fps": fps,
                            "duration_sec": seconds,
                            "num_frames": int(round(fps * seconds)) + 1,
                        },
                        "seed": int(args["seed"]) if args.get("seed") is not None else None,
                        "meta": {"api": "mcp_create_video"},
                    }
                ],
                owner=principal.user,
                source_ip=source_ip,
            )
            task = scheduler.get_task(sub["task_ids"][0])
            if task is None:
                return _tool_text({"error": "Created task vanished"}, is_error=True)
            return _tool_text(_video_status_payload(task, cfg, request))

        if name == "get_video_status":
            if not principal.has_scope("videos:read"):
                return _tool_text({"error": "Missing scope 'videos:read'"}, is_error=True)
            video_id = str(args.get("video_id") or "").strip()
            task = scheduler.get_task(video_id)
            if task is None:
                return _tool_text({"error": f"Video task not found: {video_id}"}, is_error=True)
            _ensure_compat_project_permission(principal, task["project_id"])
            return _tool_text(_video_status_payload(task, cfg, request))

        if name == "list_videos":
            if not principal.has_scope("videos:read"):
                return _tool_text({"error": "Missing scope 'videos:read'"}, is_error=True)
            limit = max(1, min(int(args.get("limit") or 20), 100))
            project_ids = _list_accessible_projects(scheduler, principal)
            tasks = scheduler.list_tasks(project_ids=project_ids, task_types=_VIDEO_TASK_TYPES, limit=limit)
            return _tool_text({"videos": [_video_status_payload(t, cfg, request) for t in tasks]})

        if name == "cancel_video":
            if not principal.has_scope("videos:write"):
                return _tool_text({"error": "Missing scope 'videos:write'"}, is_error=True)
            video_id = str(args.get("video_id") or "").strip()
            task = scheduler.get_task(video_id)
            if task is None:
                return _tool_text({"error": f"Video task not found: {video_id}"}, is_error=True)
            _ensure_compat_project_permission(principal, task["project_id"])
            ok = scheduler.cancel_task(video_id)
            if not ok:
                return _tool_text({"error": f"Cannot cancel video in status '{task.get('status')}'"}, is_error=True)
            return _tool_text({"id": video_id, "deleted": True, "status": "canceled"})

        return _tool_text({"error": f"Unknown tool: {name}"}, is_error=True)

    @router.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        principal = authenticate_request(request, cfg)
        ensure_scope(principal, "mcp:use")

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(_rpc_error(None, -32700, "Parse error"), status_code=400)

        if not isinstance(body, dict) or body.get("jsonrpc") != "2.0":
            return JSONResponse(_rpc_error(body.get("id") if isinstance(body, dict) else None, -32600, "Invalid Request"), status_code=400)

        method = body.get("method")
        req_id = body.get("id")
        params = body.get("params") or {}
        session_id = request.headers.get("mcp-session-id") or f"mcp_{uuid.uuid4().hex[:16]}"
        resp_headers = {"Mcp-Session-Id": session_id}

        if method == "notifications/initialized":
            return Response(status_code=status.HTTP_202_ACCEPTED, headers=resp_headers)

        if method == "initialize":
            return JSONResponse(
                _rpc_ok(
                    req_id,
                    {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "videoflow-gateway", "version": "1.0.0"},
                    },
                ),
                headers=resp_headers,
            )

        if method == "ping":
            return JSONResponse(_rpc_ok(req_id, {}), headers=resp_headers)

        if method == "tools/list":
            return JSONResponse(_rpc_ok(req_id, {"tools": _tool_definitions(principal)}), headers=resp_headers)

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                res = await _dispatch_tool(tool_name, tool_args, request, principal)
            except Exception as exc:
                res = _tool_text({"error": str(exc)}, is_error=True)
            return JSONResponse(_rpc_ok(req_id, res), headers=resp_headers)

        return JSONResponse(_rpc_error(req_id, -32601, f"Method not found: {method}"), status_code=200, headers=resp_headers)

    @router.delete("/mcp")
    def mcp_close_session(request: Request) -> Response:
        authenticate_request(request, cfg)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return router
