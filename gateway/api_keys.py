"""Redis-backed dynamic API key management (zero-restart create / list / revoke / RPM limit).

Keys use the format ``vf_<prefix8>_<secret>`` and are stored ONLY as SHA-256 digests in Redis.
Static tokens from ``VF_API_TOKEN`` / ``VF_API_TOKENS`` continue to work as bootstrap/admin keys.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

KEY_INDEX_SET = "apikeys:index"

DEFAULT_CLIENT_SCOPES = [
    "models:read",
    "images:write",
    "audio:write",
    "videos:read",
    "videos:write",
    "assets:read",
    "assets:write",
    "mcp:use",
]


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _parse_json_list(raw: Optional[str]) -> Optional[List[str]]:
    if raw is None or raw == "":
        return None
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(val, list):
        return None
    return [str(x) for x in val]


def _public_record(raw: Dict[str, str]) -> Dict[str, Any]:
    return {
        "key_id": raw.get("key_id", ""),
        "key_prefix": raw.get("key_prefix", ""),
        "name": raw.get("name", ""),
        "user": raw.get("user", "user"),
        "role": raw.get("role", "user"),
        "scopes": _parse_json_list(raw.get("scopes")) or [],
        "allowed_projects": _parse_json_list(raw.get("allowed_projects")),
        "allowed_models": _parse_json_list(raw.get("allowed_models")),
        "rpm_limit": int(float(raw.get("rpm_limit") or 0)),
        "created_at": float(raw.get("created_at") or 0.0),
        "expires_at": float(raw.get("expires_at") or 0.0) or None,
        "revoked": raw.get("revoked") == "1",
        "revoked_at": float(raw.get("revoked_at") or 0.0) or None,
        "last_used_at": float(raw.get("last_used_at") or 0.0) or None,
    }


@dataclass
class VerifiedApiKey:
    key_id: str
    user: str
    role: str
    scopes: Optional[List[str]]
    allowed_projects: Optional[List[str]]
    allowed_models: Optional[List[str]]
    rpm_limit: int = 0
    rate_limited: bool = False
    retry_after_sec: int = 0


class ApiKeyStore:
    """Stores hashed dynamic API keys and sliding-minute RPM counters in Redis."""

    def __init__(self, redis_client: Any):
        self.redis = redis_client

    def has_any_keys(self) -> bool:
        try:
            return int(self.redis.scard(KEY_INDEX_SET) or 0) > 0
        except Exception:
            return False

    def create_key(
        self,
        *,
        user: str,
        name: str = "",
        role: str = "user",
        scopes: Optional[List[str]] = None,
        allowed_projects: Optional[List[str]] = None,
        allowed_models: Optional[List[str]] = None,
        rpm_limit: int = 0,
        ttl_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        clean_role = role if role in {"admin", "user"} else "user"
        clean_user = (user or "user").strip()
        if not clean_user:
            raise ValueError("Field 'user' is required")

        prefix_hex = secrets.token_hex(4)
        secret_part = secrets.token_urlsafe(24)
        key_id = f"key_{prefix_hex}"
        key_prefix = f"vf_{prefix_hex}"
        raw_key = f"{key_prefix}_{secret_part}"
        key_hash = hash_api_key(raw_key)

        if scopes is None:
            resolved_scopes = ["*"] if clean_role == "admin" else list(DEFAULT_CLIENT_SCOPES)
        else:
            resolved_scopes = [str(s).strip() for s in scopes if str(s).strip()]

        now_ts = time.time()
        expires_at = (now_ts + float(ttl_sec)) if (ttl_sec is not None and ttl_sec > 0) else 0.0

        mapping = {
            "key_id": key_id,
            "key_prefix": key_prefix,
            "key_hash": key_hash,
            "name": (name or "").strip(),
            "user": clean_user,
            "role": clean_role,
            "scopes": json.dumps(resolved_scopes, ensure_ascii=False),
            "allowed_projects": "" if allowed_projects is None else json.dumps(allowed_projects, ensure_ascii=False),
            "allowed_models": "" if allowed_models is None else json.dumps(allowed_models, ensure_ascii=False),
            "rpm_limit": str(max(0, int(rpm_limit or 0))),
            "created_at": f"{now_ts:.4f}",
            "expires_at": f"{expires_at:.4f}" if expires_at > 0 else "0",
            "revoked": "0",
            "revoked_at": "0",
            "last_used_at": "0",
        }
        self.redis.hset(f"apikey:{key_id}", mapping=mapping)
        self.redis.set(f"apikey:hash:{key_hash}", key_id)
        self.redis.sadd(KEY_INDEX_SET, key_id)

        return {
            "api_key": raw_key,
            "key": _public_record(mapping),
        }

    def get_key(self, key_id: str) -> Optional[Dict[str, Any]]:
        raw = self.redis.hgetall(f"apikey:{key_id}")
        if not raw:
            return None
        return _public_record(raw)

    def list_keys(self) -> List[Dict[str, Any]]:
        key_ids = sorted(self.redis.smembers(KEY_INDEX_SET) or [])
        items: List[Dict[str, Any]] = []
        for kid in key_ids:
            rec = self.get_key(kid)
            if rec is not None:
                items.append(rec)
        items.sort(key=lambda x: float(x.get("created_at") or 0.0), reverse=True)
        return items

    def revoke_key(self, key_id: str) -> Optional[Dict[str, Any]]:
        if not self.redis.exists(f"apikey:{key_id}"):
            return None
        now_ts = time.time()
        self.redis.hset(
            f"apikey:{key_id}",
            mapping={"revoked": "1", "revoked_at": f"{now_ts:.4f}"},
        )
        return self.get_key(key_id)

    def delete_key(self, key_id: str) -> bool:
        raw = self.redis.hgetall(f"apikey:{key_id}")
        if not raw:
            return False
        key_hash = raw.get("key_hash", "")
        if key_hash:
            self.redis.delete(f"apikey:hash:{key_hash}")
        self.redis.delete(f"apikey:{key_id}")
        self.redis.srem(KEY_INDEX_SET, key_id)
        return True

    def verify_key(self, raw_token: str) -> Optional[VerifiedApiKey]:
        if not raw_token or not raw_token.startswith("vf_"):
            return None
        key_hash = hash_api_key(raw_token)
        key_id = self.redis.get(f"apikey:hash:{key_hash}")
        if not key_id:
            return None
        raw = self.redis.hgetall(f"apikey:{key_id}")
        if not raw:
            return None
        if raw.get("revoked") == "1":
            return None
        expires_at = float(raw.get("expires_at") or 0.0)
        now_ts = time.time()
        if expires_at > 0 and now_ts >= expires_at:
            return None

        # Constant-time digest verification against stored hash.
        if not secrets.compare_digest(key_hash, raw.get("key_hash", "")):
            return None

        rpm_limit = int(float(raw.get("rpm_limit") or 0))
        if rpm_limit > 0:
            bucket = int(now_ts // 60)
            counter_key = f"apikey:rpm:{key_id}:{bucket}"
            count = int(self.redis.incr(counter_key))
            if count == 1:
                self.redis.expire(counter_key, 120)
            if count > rpm_limit:
                retry_after = max(1, 60 - int(now_ts % 60))
                return VerifiedApiKey(
                    key_id=key_id,
                    user=raw.get("user", "user"),
                    role=raw.get("role", "user"),
                    scopes=_parse_json_list(raw.get("scopes")),
                    allowed_projects=_parse_json_list(raw.get("allowed_projects")),
                    allowed_models=_parse_json_list(raw.get("allowed_models")),
                    rpm_limit=rpm_limit,
                    rate_limited=True,
                    retry_after_sec=retry_after,
                )

        self.redis.hset(f"apikey:{key_id}", "last_used_at", f"{now_ts:.4f}")
        return VerifiedApiKey(
            key_id=key_id,
            user=raw.get("user", "user"),
            role=raw.get("role", "user"),
            scopes=_parse_json_list(raw.get("scopes")),
            allowed_projects=_parse_json_list(raw.get("allowed_projects")),
            allowed_models=_parse_json_list(raw.get("allowed_models")),
            rpm_limit=rpm_limit,
        )
