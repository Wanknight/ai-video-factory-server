"""Content-addressed SHA256 asset storage, idempotent cache index, and append-only audit log."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from fastapi import UploadFile

from .config import Settings

CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming chunks

MIME_OVERRIDES = {
    "mp4": "video/mp4",
    "webm": "video/webm",
    "mov": "video/quicktime",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "json": "application/json",
    "txt": "text/plain; charset=utf-8",
}

_AUDIT_LOCK = threading.Lock()
_SAFE_EXT_RE = re.compile(r"^[a-z0-9]{1,10}$")
_SAFE_ID_RE = re.compile(r"^[a-f0-9]{64}$")


def normalize_ext(filename: str | None, content_type: str | None = None, default: str = "bin") -> str:
    ext = ""
    if filename and "." in filename:
        ext = filename.rsplit(".", 1)[-1].lower().strip()
    if not ext and content_type:
        guessed = mimetypes.guess_extension(content_type.split(";")[0].strip()) or ""
        ext = guessed.lstrip(".").lower()
    if ext == "jpe":
        ext = "jpg"
    if not _SAFE_EXT_RE.match(ext):
        return default
    return ext


def guess_mime(ext: str) -> str:
    clean = ext.lstrip(".").lower()
    if clean in MIME_OVERRIDES:
        return MIME_OVERRIDES[clean]
    guessed, _ = mimetypes.guess_type(f"file.{clean}")
    return guessed or "application/octet-stream"


def compute_cache_key(
    *,
    task_type: str,
    model_id: str,
    model_rev: str,
    input_asset_hashes: List[str],
    prompt: str,
    negative_prompt: str,
    params: Dict[str, Any],
    seed: Optional[int],
) -> str:
    payload = {
        "task_type": task_type,
        "model_id": model_id,
        "model_rev": model_rev,
        "input_asset_hashes": list(input_asset_hashes),
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "params": params or {},
        "seed": seed,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_range_header(range_header: str, file_size: int) -> Tuple[int, int]:
    """Parse single-range HTTP Range header. Raises ValueError on invalid/unsatisfiable range."""
    if not range_header.startswith("bytes="):
        raise ValueError("Only bytes range is supported")
    spec = range_header[6:].strip()
    if "," in spec:
        # Keep MVP single-range to match browsers and streaming clients cleanly.
        spec = spec.split(",", 1)[0].strip()
    if "-" not in spec:
        raise ValueError("Malformed Range header")
    start_s, end_s = spec.split("-", 1)
    if start_s == "" and end_s == "":
        raise ValueError("Empty Range bounds")

    if start_s == "":
        suffix = int(end_s)
        if suffix <= 0:
            raise ValueError("Invalid suffix length")
        start = max(file_size - suffix, 0)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1

    if start < 0 or end < start or start >= file_size:
        raise ValueError("Range not satisfiable")
    end = min(end, file_size - 1)
    return start, end


class AssetStorage:
    """Content-addressed asset pool backed by disk + Redis metadata index."""

    def __init__(self, settings: Settings, redis_client: Any):
        self.settings = settings
        self.redis = redis_client
        self.settings.ensure_dirs()

    def _asset_dir(self, sha256: str) -> Path:
        return self.settings.assets_dir / sha256[:2]

    def _asset_path(self, sha256: str, ext: str) -> Path:
        return self._asset_dir(sha256) / f"{sha256}.{ext}"

    def _cache_file_path(self, cache_key: str) -> Path:
        return self.settings.cache_index_dir / cache_key[:2] / f"{cache_key}.json"

    async def save_upload(self, upload: UploadFile) -> Dict[str, Any]:
        ext = normalize_ext(upload.filename, upload.content_type)
        tmp_dir = self.settings.assets_dir / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f"{uuid.uuid4().hex}.{ext}.part"

        hasher = hashlib.sha256()
        total = 0
        try:
            with open(tmp_path, "wb") as f:
                while True:
                    chunk = await upload.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > self.settings.max_upload_bytes:
                        raise OverflowError(
                            f"File exceeds max upload size ({self.settings.max_upload_bytes // (1024 * 1024)} MB)"
                        )
                    hasher.update(chunk)
                    f.write(chunk)
            sha256 = hasher.hexdigest()
            return self._finalize_temp_file(
                tmp_path=tmp_path,
                sha256=sha256,
                ext=ext,
                size_bytes=total,
                original_name=upload.filename or "",
            )
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def save_file(self, src_path: Path, ext: Optional[str] = None, original_name: str = "") -> Dict[str, Any]:
        resolved_ext = normalize_ext(ext and f"x.{ext}" or src_path.name)
        tmp_dir = self.settings.assets_dir / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f"{uuid.uuid4().hex}.{resolved_ext}.part"

        hasher = hashlib.sha256()
        total = 0
        try:
            with open(src_path, "rb") as src, open(tmp_path, "wb") as dst:
                while True:
                    chunk = src.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    hasher.update(chunk)
                    dst.write(chunk)
            return self._finalize_temp_file(
                tmp_path=tmp_path,
                sha256=hasher.hexdigest(),
                ext=resolved_ext,
                size_bytes=total,
                original_name=original_name or src_path.name,
            )
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def save_bytes(self, data: bytes, ext: str, original_name: str = "") -> Dict[str, Any]:
        resolved_ext = normalize_ext(f"x.{ext}")
        sha256 = hashlib.sha256(data).hexdigest()
        target = self._asset_path(sha256, resolved_ext)
        target.parent.mkdir(parents=True, exist_ok=True)
        deduplicated = target.exists()
        if not deduplicated:
            tmp_dir = self.settings.assets_dir / ".tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = tmp_dir / f"{uuid.uuid4().hex}.{resolved_ext}.part"
            tmp_path.write_bytes(data)
            os.replace(tmp_path, target)
        return self._record_asset(sha256, resolved_ext, len(data), original_name, deduplicated)

    def _finalize_temp_file(
        self,
        *,
        tmp_path: Path,
        sha256: str,
        ext: str,
        size_bytes: int,
        original_name: str,
    ) -> Dict[str, Any]:
        target = self._asset_path(sha256, ext)
        target.parent.mkdir(parents=True, exist_ok=True)
        deduplicated = target.exists()
        if deduplicated:
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, target)
        return self._record_asset(sha256, ext, size_bytes, original_name, deduplicated)

    def _record_asset(
        self,
        sha256: str,
        ext: str,
        size_bytes: int,
        original_name: str,
        deduplicated: bool,
    ) -> Dict[str, Any]:
        asset_id = sha256
        meta = {
            "asset_id": asset_id,
            "sha256": sha256,
            "ext": ext,
            "size_bytes": size_bytes,
            "mime_type": guess_mime(ext),
            "original_name": original_name,
            "created_at": time.time(),
        }
        self.redis.hset(f"asset:{asset_id}", mapping={k: str(v) for k, v in meta.items()})
        meta["url"] = self.settings.build_asset_url(asset_id)
        meta["deduplicated"] = deduplicated
        return meta

    def resolve_asset(self, asset_id: str) -> Optional[Tuple[Path, Dict[str, Any]]]:
        """Resolve asset_id (sha256 or sha256.ext) to (physical_path, metadata)."""
        if not asset_id:
            return None
        clean_id = asset_id.split(".", 1)[0].lower()
        if not _SAFE_ID_RE.match(clean_id):
            return None

        raw = self.redis.hgetall(f"asset:{clean_id}")
        if raw:
            ext = raw.get("ext", "bin")
            path = self._asset_path(clean_id, ext)
            if path.exists():
                meta = dict(raw)
                meta["size_bytes"] = path.stat().st_size
                meta["mime_type"] = raw.get("mime_type") or guess_mime(ext)
                return path, meta

        # Fallback: scan shard directory in case Redis metadata was flushed.
        shard = self._asset_dir(clean_id)
        if shard.exists():
            matches = [p for p in shard.glob(f"{clean_id}.*") if p.is_file()]
            if matches:
                path = matches[0]
                ext = path.suffix.lstrip(".").lower() or "bin"
                meta = {
                    "asset_id": clean_id,
                    "sha256": clean_id,
                    "ext": ext,
                    "size_bytes": path.stat().st_size,
                    "mime_type": guess_mime(ext),
                }
                self.redis.hset(f"asset:{clean_id}", mapping={k: str(v) for k, v in meta.items()})
                return path, meta

        return None

    def asset_exists(self, asset_id: Optional[str]) -> bool:
        if not asset_id:
            return False
        return self.resolve_asset(asset_id) is not None

    def iter_file_range(self, path: Path, start: int, end: int) -> Any:
        remaining = end - start + 1
        with open(path, "rb") as f:
            f.seek(start)
            while remaining > 0:
                chunk = f.read(min(CHUNK_SIZE, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    # ------------------------------------------------------------------
    # Idempotent cache index (Redis + disk mirror, ghost-hit protected)
    # ------------------------------------------------------------------

    def lookup_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        raw = self.redis.get(f"cache:{cache_key}")
        entry: Optional[Dict[str, Any]] = None
        if raw:
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                self.redis.delete(f"cache:{cache_key}")
                return None
        else:
            disk_path = self._cache_file_path(cache_key)
            if disk_path.exists():
                try:
                    entry = json.loads(disk_path.read_text(encoding="utf-8"))
                    self.redis.set(f"cache:{cache_key}", json.dumps(entry, ensure_ascii=False))
                except (OSError, json.JSONDecodeError):
                    return None

        if not entry:
            return None

        output_asset_id = entry.get("output_asset_id")
        if not output_asset_id or not self.asset_exists(output_asset_id):
            # Ghost-hit protection: prune stale cache index and force re-computation.
            self.redis.delete(f"cache:{cache_key}")
            disk_path = self._cache_file_path(cache_key)
            if disk_path.exists():
                disk_path.unlink(missing_ok=True)
            return None

        # Also validate contact_sheet_id if referenced (don't fail cache hit if only sheet missing).
        sheet_id = entry.get("contact_sheet_id")
        if sheet_id and not self.asset_exists(sheet_id):
            entry["contact_sheet_id"] = None

        return entry

    def set_cache(self, cache_key: str, entry: Dict[str, Any]) -> None:
        encoded = json.dumps(entry, ensure_ascii=False)
        self.redis.set(f"cache:{cache_key}", encoded)
        disk_path = self._cache_file_path(cache_key)
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = disk_path.with_suffix(".tmp")
        tmp.write_text(encoded, encoding="utf-8")
        os.replace(tmp, disk_path)

    # ------------------------------------------------------------------
    # Append-only server audit log (used by metrics & cross-LAN auditing)
    # ------------------------------------------------------------------

    def append_audit_record(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        path = self.settings.audit_log_path
        with _AUDIT_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
