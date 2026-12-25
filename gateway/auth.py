"""Optional Bearer token auth with project-level isolation and proxy-aware IP extraction."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import List, Optional

from fastapi import HTTPException, Request, status

from .config import Settings


@dataclass
class AuthPrincipal:
    user: str
    role: str = "admin"  # "admin" | "user"
    allowed_projects: Optional[List[str]] = None

    def can_access_project(self, project_id: str) -> bool:
        if self.role == "admin" or self.allowed_projects is None:
            return True
        if "*" in self.allowed_projects:
            return True
        return project_id in self.allowed_projects


def extract_client_ip(request: Request, settings: Settings) -> str:
    direct_ip = request.client.host if request.client else "unknown"
    if settings.trusted_proxies and (direct_ip in settings.trusted_proxies or "*" in settings.trusted_proxies):
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            return xff.split(",")[0].strip()
        xri = request.headers.get("x-real-ip", "").strip()
        if xri:
            return xri
    return direct_ip


def authenticate_request(request: Request, settings: Settings) -> AuthPrincipal:
    if not settings.auth_enabled:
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

    if matched_entry is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthPrincipal(
        user=matched_entry.user,
        role=matched_entry.role,
        allowed_projects=matched_entry.allowed_projects,
    )


def ensure_project_permission(principal: AuthPrincipal, project_id: str) -> None:
    if not principal.can_access_project(project_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"User '{principal.user}' is not allowed to access project '{project_id}'",
        )
