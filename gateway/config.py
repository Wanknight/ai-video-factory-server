"""Configuration loader with environment variable overrides for the Video Factory gateway."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "pool_config.yaml"


@dataclass
class PoolConfig:
    name: str
    description: str
    worker_script: str
    task_types: List[str]
    default_model_id: str
    model_rev: str
    model_path: str


@dataclass
class CardAssignment:
    gpu_id: int
    pool: str


@dataclass
class ModelRoute:
    pool: str
    model_id: str


@dataclass
class TokenEntry:
    user: str
    role: str = "user"  # "admin" | "user"
    allowed_projects: Optional[List[str]] = None  # None or ["*"] => all projects


@dataclass
class Settings:
    config_path: Path
    active_profile: str
    host: str
    port: int
    redis_url: str
    workspace_dir: Path
    models_dir: Path
    max_upload_bytes: int
    heartbeat_ttl_sec: int
    heartbeat_reaper_interval_sec: int
    public_base_url: str
    trusted_proxies: List[str]
    priorities: List[str]
    pools: Dict[str, PoolConfig]
    model_routes: Dict[str, ModelRoute]
    cards: List[CardAssignment]
    default_window_hours: int
    alert_disk_free_gb_min: float
    alert_queue_depth_max: int
    tokens: Dict[str, TokenEntry] = field(default_factory=dict)
    asset_signing_secret: str = ""
    asset_url_ttl_sec: int = 1800
    cors_origins: List[str] = field(default_factory=list)

    @property
    def auth_enabled(self) -> bool:
        return bool(self.tokens)

    @property
    def assets_dir(self) -> Path:
        return self.workspace_dir / "assets"

    @property
    def cache_index_dir(self) -> Path:
        return self.workspace_dir / "cache_index"

    @property
    def projects_dir(self) -> Path:
        return self.workspace_dir / "projects"

    @property
    def audit_dir(self) -> Path:
        return self.workspace_dir / "audit"

    @property
    def audit_log_path(self) -> Path:
        return self.audit_dir / "tasks.jsonl"

    def ensure_dirs(self) -> None:
        for path in (
            self.workspace_dir,
            self.assets_dir,
            self.assets_dir / ".tmp",
            self.cache_index_dir,
            self.projects_dir,
            self.audit_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def build_asset_url(self, asset_id: str, *, base_url: Optional[str] = None) -> str:
        rel = f"/v1/assets/{asset_id}"
        origin = (base_url if base_url is not None else self.public_base_url).strip().rstrip("/")
        if origin:
            return f"{origin}{rel}"
        return rel

    def sign_asset_params(self, asset_id: str, *, ttl_sec: Optional[int] = None) -> Tuple[int, str]:
        """Return (exp_unix_ts, hmac_sha256_hex) for short-lived asset download URLs."""
        clean_id = asset_id.split(".", 1)[0].lower()
        ttl = max(60, int(ttl_sec if ttl_sec is not None else self.asset_url_ttl_sec))
        exp = int(time.time()) + ttl
        msg = f"{clean_id}:{exp}".encode("utf-8")
        secret = self.asset_signing_secret.encode("utf-8")
        sig = hmac.new(secret, msg, hashlib.sha256).hexdigest()
        return exp, sig

    def verify_asset_signature(self, asset_id: str, exp: int, sig: str) -> bool:
        """Verify HMAC-SHA256 asset URL signature and expiration."""
        if not self.asset_signing_secret or not sig:
            return False
        if exp < int(time.time()):
            return False
        clean_id = asset_id.split(".", 1)[0].lower()
        msg = f"{clean_id}:{exp}".encode("utf-8")
        expected = hmac.new(self.asset_signing_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, sig)

    def build_signed_asset_url(
        self,
        asset_id: str,
        *,
        base_url: Optional[str] = None,
        ttl_sec: Optional[int] = None,
    ) -> str:
        url = self.build_asset_url(asset_id, base_url=base_url)
        if not self.auth_enabled:
            return url
        exp, sig = self.sign_asset_params(asset_id, ttl_sec=ttl_sec)
        return f"{url}?exp={exp}&sig={sig}"

    def card_pool_map(self) -> Dict[int, str]:
        return {c.gpu_id: c.pool for c in self.cards}

    def pool_names(self) -> List[str]:
        return list(self.pools.keys())

    def pools_with_cards(self) -> set:
        """Pools the active profile actually gives at least one card to."""
        return {c.pool for c in self.cards}

    def resolve_route(self, task_type: str, model_id: Optional[str] = None) -> Tuple[str, str, str]:
        """Resolve (pool_name, canonical_model_id, model_rev) for a submitted task.

        Raises ValueError when the active profile gives the target pool no card: such a
        task could never be picked up and would sit in the queue forever.
        """
        pool, canonical_model_id, model_rev = self._resolve_route_by_config(task_type, model_id)
        if pool not in self.pools_with_cards():
            raise ValueError(
                f"Model '{canonical_model_id}' routes to pool '{pool}', which has no card under the active "
                f"profile '{self.active_profile}', so the task would never run. Switch layout with "
                f"VF_POOL_PROFILE=<profile> (see config/pool_config.yaml) or drop this model."
            )
        return pool, canonical_model_id, model_rev

    def _resolve_route_by_config(self, task_type: str, model_id: Optional[str] = None) -> Tuple[str, str, str]:
        """Resolve (pool_name, canonical_model_id, model_rev) purely from configuration.

        Checks `model_id` first (exact and case-insensitive) so cross-model sweeps route
        each variant to its matching pool queue; falls back to `task_type` matching.
        """
        task_type_norm = (task_type or "").strip().lower()
        model_norm = (model_id or "").strip()

        if model_norm:
            route = self.model_routes.get(model_norm) or self.model_routes.get(model_norm.lower())
            if route is not None:
                pool_cfg = self.pools[route.pool]
                return route.pool, route.model_id, pool_cfg.model_rev
            if model_norm in self.pools:
                pool_cfg = self.pools[model_norm]
                return pool_cfg.name, pool_cfg.default_model_id, pool_cfg.model_rev
            raise ValueError(f"Unknown model_id '{model_id}' for task_type '{task_type}'")

        for pool_name, pool_cfg in self.pools.items():
            if task_type_norm in {t.lower() for t in pool_cfg.task_types}:
                return pool_name, pool_cfg.default_model_id, pool_cfg.model_rev

        raise ValueError(f"Cannot resolve target pool for task_type='{task_type}', model_id='{model_id}'")


def _parse_tokens_env() -> Dict[str, TokenEntry]:
    tokens: Dict[str, TokenEntry] = {}

    single_token = os.getenv("VF_API_TOKEN", "").strip()
    if single_token:
        tokens[single_token] = TokenEntry(user="default", role="admin", allowed_projects=None)

    raw_multi = os.getenv("VF_API_TOKENS", "").strip()
    if not raw_multi:
        return tokens

    data: Any
    candidate_path = Path(raw_multi)
    if candidate_path.exists() and candidate_path.is_file():
        text = candidate_path.read_text(encoding="utf-8")
        if candidate_path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
    else:
        data = json.loads(raw_multi)

    if not isinstance(data, dict):
        raise ValueError("VF_API_TOKENS must be a JSON/YAML mapping of token -> metadata")

    for tok, meta in data.items():
        if not tok:
            continue
        if isinstance(meta, str):
            tokens[tok] = TokenEntry(user=meta, role="user", allowed_projects=None)
        elif isinstance(meta, dict):
            allowed = meta.get("allowed_projects")
            if allowed == "*" or allowed is None:
                allowed_list: Optional[List[str]] = None
            elif isinstance(allowed, list):
                allowed_list = [str(p) for p in allowed]
            else:
                allowed_list = [str(allowed)]
            tokens[tok] = TokenEntry(
                user=str(meta.get("user") or "user"),
                role=str(meta.get("role") or "user"),
                allowed_projects=allowed_list,
            )
    return tokens


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_truthy_env(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def check_insecure_startup(settings: Settings, *, allow_insecure: Optional[str] = None) -> Optional[str]:
    """Refuse to expose an unauthenticated gateway on a non-loopback address.

    With no API token configured every caller is an administrator. That is fine on a
    developer's loopback interface and dangerous anywhere else. Returns a human-readable
    reason when the startup must be refused, or ``None`` when it is acceptable.

    ``allow_insecure`` defaults to the ``VF_ALLOW_INSECURE`` environment variable; only an
    explicit truthy value opts in.
    """
    if settings.auth_enabled:
        return None
    host = (settings.host or "").strip().lower().strip("[]")
    if host in _LOOPBACK_HOSTS:
        return None
    if allow_insecure is None:
        allow_insecure = os.getenv("VF_ALLOW_INSECURE")
    if _is_truthy_env(allow_insecure):
        return None
    return (
        f"Refusing to start: no API token is configured and the gateway would bind to "
        f"'{settings.host}', so everyone who can reach it would be an administrator. "
        "Either set VF_API_TOKEN (or VF_API_TOKENS), or bind to loopback with VF_HOST=127.0.0.1, "
        "or set VF_ALLOW_INSECURE=1 to accept an unauthenticated gateway on a trusted network."
    )


def load_settings(config_path: Optional[str | Path] = None) -> Settings:
    path = Path(config_path or os.getenv("VF_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    server_cfg = raw.get("server", {})
    redis_cfg = raw.get("redis", {})
    paths_cfg = raw.get("paths", {})
    mon_cfg = raw.get("monitoring", {})

    active_profile = os.getenv("VF_POOL_PROFILE") or str(raw.get("active_profile", "arena"))
    profiles = raw.get("profiles", {})
    if active_profile not in profiles:
        raise ValueError(f"Profile '{active_profile}' not found in {path}")

    pools: Dict[str, PoolConfig] = {}
    for name, p in (raw.get("pools") or {}).items():
        pools[name] = PoolConfig(
            name=name,
            description=str(p.get("description", "")),
            worker_script=str(p.get("worker_script", "")),
            task_types=[str(x) for x in p.get("task_types", [])],
            default_model_id=str(p.get("default_model_id", name)),
            model_rev=str(p.get("model_rev", "v1")),
            model_path=str(p.get("model_path", "")),
        )

    model_routes: Dict[str, ModelRoute] = {}
    for alias, r in (raw.get("model_routes") or {}).items():
        model_routes[str(alias)] = ModelRoute(pool=str(r["pool"]), model_id=str(r["model_id"]))
        model_routes[str(alias).lower()] = ModelRoute(pool=str(r["pool"]), model_id=str(r["model_id"]))

    cards = [
        CardAssignment(gpu_id=int(item["gpu_id"]), pool=str(item["pool"]))
        for item in profiles[active_profile].get("cards", [])
    ]

    max_upload_mb = int(os.getenv("VF_MAX_UPLOAD_MB") or server_cfg.get("max_upload_mb", 200))
    trusted_raw = os.getenv("VF_TRUSTED_PROXIES")
    if trusted_raw is None:
        trusted_raw = str(server_cfg.get("trusted_proxies", ""))
    trusted_proxies = [x.strip() for x in trusted_raw.split(",") if x.strip()]

    cors_raw = os.getenv("VF_CORS_ORIGINS")
    if cors_raw is None:
        cfg_cors = server_cfg.get("cors_origins", "")
        if isinstance(cfg_cors, list):
            cors_origins = [str(x).strip() for x in cfg_cors if str(x).strip()]
        else:
            cors_origins = [x.strip() for x in str(cfg_cors).split(",") if x.strip()]
    else:
        cors_origins = [x.strip() for x in cors_raw.split(",") if x.strip()]

    tokens = _parse_tokens_env()
    explicit_secret = (os.getenv("VF_ASSET_SIGNING_SECRET") or str(server_cfg.get("asset_signing_secret", ""))).strip()
    if explicit_secret:
        asset_signing_secret = explicit_secret
    elif tokens:
        # Stable across single-gateway restarts with the same tokens so issued URLs remain valid.
        material = "vf-asset-sig:" + "|".join(sorted(tokens.keys()))
        asset_signing_secret = hashlib.sha256(material.encode("utf-8")).hexdigest()
    else:
        asset_signing_secret = secrets.token_hex(32)

    asset_url_ttl_sec = int(os.getenv("VF_ASSET_URL_TTL_SEC") or server_cfg.get("asset_url_ttl_sec", 1800))

    settings = Settings(
        config_path=path,
        active_profile=active_profile,
        host=os.getenv("VF_HOST") or str(server_cfg.get("host", "0.0.0.0")),
        port=int(os.getenv("VF_PORT") or server_cfg.get("port", 8000)),
        redis_url=os.getenv("REDIS_URL") or str(redis_cfg.get("url", "redis://127.0.0.1:6379/0")),
        workspace_dir=Path(os.getenv("VF_WORKSPACE_DIR") or str(paths_cfg.get("workspace_dir", "/bmcp/workspace"))),
        models_dir=Path(os.getenv("VF_MODELS_DIR") or str(paths_cfg.get("models_dir", "/bmcp/models"))),
        max_upload_bytes=max_upload_mb * 1024 * 1024,
        heartbeat_ttl_sec=int(os.getenv("VF_HEARTBEAT_TTL_SEC") or server_cfg.get("heartbeat_ttl_sec", 30)),
        heartbeat_reaper_interval_sec=int(
            os.getenv("VF_HEARTBEAT_REAPER_INTERVAL_SEC") or server_cfg.get("heartbeat_reaper_interval_sec", 10)
        ),
        public_base_url=(os.getenv("VF_PUBLIC_BASE_URL") or str(server_cfg.get("public_base_url", ""))).strip(),
        trusted_proxies=trusted_proxies,
        priorities=[str(p).upper() for p in raw.get("priorities", ["P0", "P1", "P2"])],
        pools=pools,
        model_routes=model_routes,
        cards=cards,
        default_window_hours=int(mon_cfg.get("default_window_hours", 24)),
        alert_disk_free_gb_min=float(mon_cfg.get("alert_disk_free_gb_min", 100.0)),
        alert_queue_depth_max=int(mon_cfg.get("alert_queue_depth_max", 200)),
        tokens=tokens,
        asset_signing_secret=asset_signing_secret,
        asset_url_ttl_sec=asset_url_ttl_sec,
        cors_origins=cors_origins,
    )
    settings.ensure_dirs()
    return settings
