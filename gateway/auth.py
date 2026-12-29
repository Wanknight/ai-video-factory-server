"""Optional Bearer token auth with project-level isolation and proxy-aware IP extraction."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import List, Optional

from fastapi import HTTPException, Request, status

from .config import Settings


_AUTH_MODEL_ALIASES = {
    "tts-1": "qwen3-tts-asr",
    "tts-1-hd": "qwen3-tts-asr",
    "qwen3-tts": "qwen3-tts-asr",
    "qwen-tts": "qwen3-tts-asr",
    "qwen-image-t2i": "qwen-image",
    "wan2.2-i2v": "wan22",
    "wan22-i2v": "wan22",
    "wan2.2": "wan22",
    "ltx-2.5": "ltx25",
    "minimax-h3": "h3",
}


def _canon_model_name(name: str) -> str:
    low = (name or "").strip().lower()
    return _AUTH_MODEL_ALIASES.get(low, low)


@dataclass
class AuthPrincipal:
    user: str
    role: str = "admin"  # "admin" | "user"
    allowed_projects: Optional[List[str]] = None
    key_id: Optional[str] = None
    scopes: Optional[List[str]] = None  # None or ["*"] => all scopes
    allowed_models: Optional[List[str]] = None  # None or ["*"] => all models

    def can_access_project(self, project_id: str) -> bool:
        if self.role == "admin" or self.allowed_projects is None:
            return True
        if "*" in self.allowed_projects:
            return True
        return project_id in self.allowed_projects

    def has_scope(self, scope: str) -> bool:
        if self.role == "admin" or self.scopes is None:
            return True
        if "*" in self.scopes:
            return True
        return scope in self.scopes

    def can_use_model(self, model_id: str) -> bool:
        if self.role == "admin" or self.allowed_models is None:
            return True
        if "*" in self.allowed_models:
            return True
        target = _canon_model_name(model_id)
        return any(_canon_model_name(m) == target for m in self.allowed_models)


def is_trusted_proxy(request: Request, settings: Settings) -> bool:
    direct_ip = request.client.host if request.client else ""
    return bool(settings.trusted_proxies and (direct_ip in settings.trusted_proxies or "*" in settings.trusted_proxies))


def extract_client_ip(request: Request, settings: Settings) -> str:
    direct_ip = request.client.host if request.client else "unknown"
    if is_trusted_proxy(request, settings):
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            return xff.split(",")[0].strip()
        xri = request.headers.get("x-real-ip", "").strip()
        if xri:
            return xri
    return direct_ip


def extract_request_base_url(request: Request, settings: Settings) -> str:
    """Resolve client-facing origin for signed asset URLs behind dual-LAN reverse proxies.

    Honors ``X-Forwarded-Proto`` / ``X-Forwarded-Host`` ONLY when the immediate peer is in
    ``settings.trusted_proxies``. Falls back to ``settings.public_base_url`` (may be empty,
    yielding relative URLs like ``/v1/assets/{id}``).
    """
    if settings.public_base_url:
        return settings.public_base_url.rstrip("/")
    if is_trusted_proxy(request, settings):
        xf_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        xf_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
        if not xf_host:
            xf_host = request.headers.get("host", "").strip()
        if xf_host:
            scheme = xf_proto if xf_proto in {"http", "https"} else request.url.scheme
            # Guard against malformed header values containing whitespace or path slashes.
            if all(ch not in xf_host for ch in (" ", "/", "\\", "@", "?", "#")):
                return f"{scheme}://{xf_host}".rstrip("/")
    return ""


def authenticate_request(request: Request, settings: Settings) -> AuthPrincipal:
    api_keys = getattr(getattr(request, "app", None), "state", None)
    key_store = getattr(api_keys, "api_keys", None) if api_keys is not None else None
    has_dynamic_keys = bool(key_store and key_store.has_any_keys())

    if not settings.auth_enabled and not has_dynamic_keys:
        owner = request.headers.get("x-vf-owner", "").strip() or "anonymous"
        return AuthPrincipal(user=owner, role="admin", allowed_projects=None)

    auth_header = request.headers.get("authorization", "").strip()
    token = ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    if not token:
        token = request.headers.get("x-api-key", "").strip()

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    matched_entry = None
    for configured_token, entry in settings.tokens.items():
        if secrets.compare_digest(token, configured_token):
            matched_entry = entry
            break

    if matched_entry is not None:
        return AuthPrincipal(
            user=matched_entry.user,
            role=matched_entry.role,
            allowed_projects=matched_entry.allowed_projects,
        )

    if key_store is not None:
        verified = key_store.verify_key(token)
        if verified is not None:
            if verified.rate_limited:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded ({verified.rpm_limit} rpm)",
                    headers={"Retry-After": str(verified.retry_after_sec)},
                )
            return AuthPrincipal(
                user=verified.user,
                role=verified.role,
                allowed_projects=verified.allowed_projects,
                key_id=verified.key_id,
                scopes=verified.scopes,
                allowed_models=verified.allowed_models,
            )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def ensure_scope(principal: AuthPrincipal, scope: str) -> None:
    if not principal.has_scope(scope):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Key for user '{principal.user}' lacks required scope '{scope}'",
        )


def ensure_project_permission(principal: AuthPrincipal, project_id: str) -> None:
    if not principal.can_access_project(project_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"User '{principal.user}' is not allowed to access project '{project_id}'",
        )
