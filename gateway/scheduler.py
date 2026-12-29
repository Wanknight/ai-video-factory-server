"""Redis Fair Round-Robin + 3-tier priority scheduler with atomic Lua dequeue."""

from __future__ import annotations

import itertools
import json
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .config import Settings
from .schemas import (
    BatchStatusSummary,
    ExperimentSweepRequest,
    Priority,
    SweepMode,
    TaskStatus,
)
from .storage import AssetStorage, compute_cache_key

# Atomic enqueue:
# KEYS[1] = q:{pool}:{priority}:{project_id}
# KEYS[2] = ring:{pool}:{priority}
# KEYS[3] = ring_set:{pool}:{priority}
# ARGV[1] = task_id
# ARGV[2] = project_id
ENQUEUE_LUA = """
redis.call('RPUSH', KEYS[1], ARGV[1])
if redis.call('SADD', KEYS[3], ARGV[2]) == 1 then
    redis.call('RPUSH', KEYS[2], ARGV[2])
end
return 1
"""

# Atomic dequeue with strict P0 -> P1 -> P2 priority & per-project Fair Round-Robin.
# Loops past consecutive canceled tasks and removes empty project queues from ring/ring_set.
# KEYS[1..3] = ring:{pool}:{P0}, ring:{pool}:{P1}, ring:{pool}:{P2}
# KEYS[4..6] = ring_set:{pool}:{P0}, ring_set:{pool}:{P1}, ring_set:{pool}:{P2}
# ARGV[1] = pool
# ARGV[2] = gpu_id
# ARGV[3] = now_ts (float string)
# ARGV[4] = priority count (always 3)
DEQUEUE_LUA = """
local pool = ARGV[1]
local gpu_id = ARGV[2]
local now_ts = tonumber(ARGV[3])
local priorities = {'P0', 'P1', 'P2'}

for pi = 1, #priorities do
    local prio = priorities[pi]
    local ring_key = KEYS[pi]
    local ring_set_key = KEYS[pi + 3]

    -- Guard against stale ring entries in a single atomic pass
    local max_projects = redis.call('LLEN', ring_key)
    local tried = 0
    while tried < max_projects do
        local project_id = redis.call('LPOP', ring_key)
        if not project_id then
            break
        end
        tried = tried + 1
        local q_key = 'q:' .. pool .. ':' .. prio .. ':' .. project_id
        local found_task_id = nil

        while true do
            local tid = redis.call('LPOP', q_key)
            if not tid then
                break
            end
            local task_key = 'task:' .. tid
            local status = redis.call('HGET', task_key, 'status')
            if status == 'queued' then
                found_task_id = tid
                break
            end
            -- Otherwise task is canceled or already handled; skip it.
        end

        if redis.call('LLEN', q_key) > 0 then
            redis.call('RPUSH', ring_key, project_id)
        else
            redis.call('SREM', ring_set_key, project_id)
        end

        if found_task_id then
            local task_key = 'task:' .. found_task_id
            local created_at = tonumber(redis.call('HGET', task_key, 'created_at') or now_ts)
            local wait_sec = math.max(0, now_ts - created_at)
            redis.call('HSET', task_key,
                'status', 'running',
                'gpu_id', gpu_id,
                'started_at', tostring(now_ts),
                'queue_wait_sec', string.format('%.4f', wait_sec)
            )
            redis.call('SADD', 'tasks:running', found_task_id)
            return {found_task_id, project_id, prio}
        end
    end
end
return nil
"""


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _format_variant_label(overrides: Dict[str, Any], index: int) -> str:
    if not overrides:
        return f"v{index:02d}"
    parts = []
    for k, v in overrides.items():
        s = str(v)
        if len(s) > 20:
            s = s[:17] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


class FairScheduler:
    """Manages Redis queues, Lua atomic dispatch, heartbeats, cancellation, and experiments."""

    def __init__(self, settings: Settings, redis_client: Any, storage: AssetStorage):
        self.settings = settings
        self.redis = redis_client
        self.storage = storage
        self._enqueue_script = self.redis.register_script(ENQUEUE_LUA)
        self._dequeue_script = self.redis.register_script(DEQUEUE_LUA)

    def _queue_key(self, pool: str, priority: str, project_id: str) -> str:
        return f"q:{pool}:{priority}:{project_id}"

    def _ring_key(self, pool: str, priority: str) -> str:
        return f"ring:{pool}:{priority}"

    def _ring_set_key(self, pool: str, priority: str) -> str:
        return f"ring_set:{pool}:{priority}"

    def _resolve_input_hashes(self, input_asset_ids: List[str]) -> Tuple[List[str], List[str]]:
        canonical_ids: List[str] = []
        hashes: List[str] = []
        for aid in input_asset_ids:
            resolved = self.storage.resolve_asset(aid)
            if resolved is not None:
                _, meta = resolved
                canonical_ids.append(meta["asset_id"])
                hashes.append(meta["sha256"])
            else:
                # Allow pre-registered hash references (e.g. from unit tests or external URLs)
                canonical_ids.append(aid)
                hashes.append(aid)
        return canonical_ids, hashes

    def _write_task_hash(self, task_id: str, data: Dict[str, Any]) -> None:
        encoded: Dict[str, str] = {}
        for k, v in data.items():
            if v is None:
                encoded[k] = ""
            elif isinstance(v, (dict, list)):
                encoded[k] = json.dumps(v, ensure_ascii=False)
            elif isinstance(v, bool):
                encoded[k] = "1" if v else "0"
            else:
                encoded[k] = str(v)
        self.redis.hset(f"task:{task_id}", mapping=encoded)

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        raw = self.redis.hgetall(f"task:{task_id}")
        if not raw:
            return None
        output_asset_id = raw.get("output_asset_id") or None
        contact_sheet_id = raw.get("contact_sheet_id") or None
        return {
            "task_id": raw["task_id"],
            "batch_id": raw.get("batch_id", ""),
            "exp_id": raw.get("exp_id") or None,
            "project_id": raw.get("project_id", ""),
            "priority": raw.get("priority", "P1"),
            "pool": raw.get("pool", ""),
            "task_type": raw.get("task_type", ""),
            "model_id": raw.get("model_id", ""),
            "model_rev": raw.get("model_rev", "v1"),
            "status": raw.get("status", "queued"),
            "prompt": raw.get("prompt", ""),
            "negative_prompt": raw.get("negative_prompt", ""),
            "params": json.loads(raw["params"]) if raw.get("params") else {},
            "seed": _safe_int(raw.get("seed")),
            "input_asset_ids": json.loads(raw["input_asset_ids"]) if raw.get("input_asset_ids") else [],
            "input_asset_hashes": json.loads(raw["input_asset_hashes"]) if raw.get("input_asset_hashes") else [],
            "output_asset_id": output_asset_id,
            "output_url": self.settings.build_asset_url(output_asset_id) if output_asset_id else None,
            "contact_sheet_id": contact_sheet_id,
            "contact_sheet_url": self.settings.build_asset_url(contact_sheet_id) if contact_sheet_id else None,
            "extra_outputs": json.loads(raw["extra_outputs"]) if raw.get("extra_outputs") else {},
            "gpu_id": _safe_int(raw.get("gpu_id")),
            "queue_wait_sec": _safe_float(raw.get("queue_wait_sec")),
            "infer_sec": _safe_float(raw.get("infer_sec")),
            "peak_vram_gb": _safe_float(raw.get("peak_vram_gb")),
            "cache_hit": raw.get("cache_hit") == "1",
            "cache_key": raw.get("cache_key", ""),
            "error": raw.get("error") or None,
            "owner": raw.get("owner", "anonymous"),
            "source_ip": raw.get("source_ip", ""),
            "meta": json.loads(raw["meta"]) if raw.get("meta") else {},
            "created_at": _safe_float(raw.get("created_at")) or 0.0,
            "started_at": _safe_float(raw.get("started_at")),
            "finished_at": _safe_float(raw.get("finished_at")),
        }

    def enqueue_task(self, pool: str, priority: str, project_id: str, task_id: str) -> None:
        self._enqueue_script(
            keys=[
                self._queue_key(pool, priority, project_id),
                self._ring_key(pool, priority),
                self._ring_set_key(pool, priority),
            ],
            args=[task_id, project_id],
        )

    def dequeue_task(self, pool: str, gpu_id: int) -> Optional[Dict[str, Any]]:
        now_ts = time.time()
        result = self._dequeue_script(
            keys=[
                self._ring_key(pool, "P0"),
                self._ring_key(pool, "P1"),
                self._ring_key(pool, "P2"),
                self._ring_set_key(pool, "P0"),
                self._ring_set_key(pool, "P1"),
                self._ring_set_key(pool, "P2"),
            ],
            args=[pool, str(gpu_id), f"{now_ts:.4f}", "3"],
        )
        if not result:
            return None
        task_id = result[0]
        if isinstance(task_id, bytes):
            task_id = task_id.decode("utf-8")
        return self.get_task(task_id)

    def _audit_task(self, task: Dict[str, Any]) -> None:
        self.storage.append_audit_record(
            {
                "ts": time.time(),
                "task_id": task["task_id"],
                "batch_id": task["batch_id"],
                "exp_id": task.get("exp_id"),
                "project_id": task["project_id"],
                "priority": task["priority"],
                "pool": task["pool"],
                "task_type": task["task_type"],
                "model_id": task["model_id"],
                "model_rev": task.get("model_rev", "v1"),
                "status": task["status"],
                "gpu_id": task.get("gpu_id"),
                "queue_wait_sec": task.get("queue_wait_sec"),
                "infer_sec": task.get("infer_sec"),
                "peak_vram_gb": task.get("peak_vram_gb"),
                "cache_hit": task.get("cache_hit", False),
                "cache_key": task.get("cache_key", ""),
                "seed": task.get("seed"),
                "output_asset_id": task.get("output_asset_id"),
                "contact_sheet_id": task.get("contact_sheet_id"),
                "error": task.get("error"),
                "owner": task.get("owner", "anonymous"),
                "source_ip": task.get("source_ip", ""),
            }
        )

    def submit_batch(
        self,
        *,
        project_id: str,
        priority: Priority,
        use_cache: bool,
        tasks: List[Dict[str, Any]],
        owner: str,
        source_ip: str,
        exp_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        batch_id = f"batch_{uuid.uuid4().hex[:12]}"
        prio = priority.value
        now_ts = time.time()

        # Validate every task's route before writing anything. Resolving inside the loop
        # below used to let the tasks before a bad one get queued (and the batch
        # registered) while the client only saw a 400, with no id to cancel them by.
        for spec in tasks:
            self.settings.resolve_route(spec["task_type"], spec.get("model_id"))

        task_ids: List[str] = []
        cache_hit_count = 0
        queued_count = 0

        self.redis.sadd("projects:active", project_id)
        self.redis.sadd(f"project:{project_id}:batches", batch_id)
        self.redis.hset(
            f"batch:{batch_id}",
            mapping={
                "batch_id": batch_id,
                "project_id": project_id,
                "priority": prio,
                "exp_id": exp_id or "",
                "owner": owner,
                "source_ip": source_ip,
                "created_at": str(now_ts),
            },
        )

        for spec in tasks:
            pool, canonical_model_id, default_rev = self.settings.resolve_route(
                spec["task_type"], spec.get("model_id")
            )
            model_rev = str(spec.get("model_rev") or default_rev)
            input_ids, input_hashes = self._resolve_input_hashes(spec.get("input_asset_ids") or [])
            prompt = str(spec.get("prompt") or "")
            negative_prompt = str(spec.get("negative_prompt") or "")
            params = dict(spec.get("params") or {})
            seed = spec.get("seed")
            meta = dict(spec.get("meta") or {})

            cache_key = compute_cache_key(
                task_type=spec["task_type"],
                model_id=canonical_model_id,
                model_rev=model_rev,
                input_asset_hashes=input_hashes,
                prompt=prompt,
                negative_prompt=negative_prompt,
                params=params,
                seed=seed,
            )

            task_id = f"task_{uuid.uuid4().hex[:12]}"
            cached = self.storage.lookup_cache(cache_key) if use_cache else None

            if cached is not None:
                task_data = {
                    "task_id": task_id,
                    "batch_id": batch_id,
                    "exp_id": exp_id,
                    "project_id": project_id,
                    "priority": prio,
                    "pool": pool,
                    "task_type": spec["task_type"],
                    "model_id": canonical_model_id,
                    "model_rev": model_rev,
                    "status": TaskStatus.SUCCEEDED.value,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "params": params,
                    "seed": seed,
                    "input_asset_ids": input_ids,
                    "input_asset_hashes": input_hashes,
                    "output_asset_id": cached.get("output_asset_id"),
                    "contact_sheet_id": cached.get("contact_sheet_id"),
                    "extra_outputs": cached.get("extra_outputs") or {},
                    "gpu_id": None,
                    "queue_wait_sec": 0.0,
                    "infer_sec": 0.0,
                    "peak_vram_gb": 0.0,
                    "cache_hit": True,
                    "cache_key": cache_key,
                    "error": None,
                    "owner": owner,
                    "source_ip": source_ip,
                    "meta": meta,
                    "created_at": now_ts,
                    "started_at": now_ts,
                    "finished_at": now_ts,
                }
                self._write_task_hash(task_id, task_data)
                cache_hit_count += 1
                self._audit_task(self.get_task(task_id))
            else:
                task_data = {
                    "task_id": task_id,
                    "batch_id": batch_id,
                    "exp_id": exp_id,
                    "project_id": project_id,
                    "priority": prio,
                    "pool": pool,
                    "task_type": spec["task_type"],
                    "model_id": canonical_model_id,
                    "model_rev": model_rev,
                    "status": TaskStatus.QUEUED.value,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "params": params,
                    "seed": seed,
                    "input_asset_ids": input_ids,
                    "input_asset_hashes": input_hashes,
                    "output_asset_id": None,
                    "contact_sheet_id": None,
                    "extra_outputs": {},
                    "gpu_id": None,
                    "queue_wait_sec": None,
                    "infer_sec": None,
                    "peak_vram_gb": None,
                    "cache_hit": False,
                    "cache_key": cache_key,
                    "error": None,
                    "owner": owner,
                    "source_ip": source_ip,
                    "meta": meta,
                    "created_at": now_ts,
                    "started_at": None,
                    "finished_at": None,
                }
                self._write_task_hash(task_id, task_data)
                self.enqueue_task(pool, prio, project_id, task_id)
                queued_count += 1

            self.redis.rpush(f"batch:{batch_id}:tasks", task_id)
            self.redis.rpush(f"project:{project_id}:tasks", task_id)
            task_ids.append(task_id)

        return {
            "batch_id": batch_id,
            "project_id": project_id,
            "priority": prio,
            "task_ids": task_ids,
            "cache_hit_count": cache_hit_count,
            "queued_count": queued_count,
        }

    def expand_sweep_variants(self, req: ExperimentSweepRequest) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Expand variants dict via Cartesian product into (task_spec, overrides) tuples."""
        top_level_keys = {"model_id", "prompt", "negative_prompt", "seed", "input_asset_ids", "task_type", "model_rev"}
        variants = req.variants or {}

        if not variants:
            base = {
                "task_type": req.task_type,
                "model_id": req.model_id,
                "input_asset_ids": list(req.input_asset_ids),
                "prompt": req.prompt,
                "negative_prompt": req.negative_prompt,
                "params": dict(req.params),
                "seed": req.seed,
                "meta": dict(req.meta),
            }
            return [(base, {})]

        keys = list(variants.keys())
        value_lists = [variants[k] if isinstance(variants[k], list) and variants[k] else [variants[k]] for k in keys]

        expanded: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for idx, combo in enumerate(itertools.product(*value_lists)):
            overrides = dict(zip(keys, combo))
            params = dict(req.params)
            spec: Dict[str, Any] = {
                "task_type": req.task_type,
                "model_id": req.model_id,
                "input_asset_ids": list(req.input_asset_ids),
                "prompt": req.prompt,
                "negative_prompt": req.negative_prompt,
                "seed": req.seed,
                "meta": dict(req.meta),
            }
            for k, v in overrides.items():
                if k in top_level_keys:
                    spec[k] = v
                else:
                    params[k] = v
            spec["params"] = params
            spec["meta"]["variant_index"] = idx
            spec["meta"]["variant_label"] = _format_variant_label(overrides, idx)
            spec["meta"]["variant_overrides"] = overrides
            expanded.append((spec, overrides))
        return expanded

    def submit_experiment_sweep(
        self,
        req: ExperimentSweepRequest,
        *,
        owner: str,
        source_ip: str,
    ) -> Dict[str, Any]:
        exp_id = f"exp_{uuid.uuid4().hex[:12]}"
        expanded = self.expand_sweep_variants(req)
        tasks = [item[0] for item in expanded]

        batch = self.submit_batch(
            project_id=req.project_id,
            priority=req.priority,
            use_cache=req.use_cache,
            tasks=tasks,
            owner=owner,
            source_ip=source_ip,
            exp_id=exp_id,
        )

        variant_meta = []
        for idx, (task_id, (spec, overrides)) in enumerate(zip(batch["task_ids"], expanded)):
            variant_meta.append(
                {
                    "index": idx,
                    "label": spec["meta"].get("variant_label", f"v{idx:02d}"),
                    "task_id": task_id,
                    "overrides": overrides,
                }
            )

        self.redis.hset(
            f"exp:{exp_id}",
            mapping={
                "exp_id": exp_id,
                "batch_id": batch["batch_id"],
                "project_id": req.project_id,
                "mode": req.mode.value,
                "task_type": req.task_type,
                "variant_count": str(len(tasks)),
                "variants_json": json.dumps(variant_meta, ensure_ascii=False),
                "comparison_grid_id": "",
                "created_at": str(time.time()),
            },
        )
        return {
            "exp_id": exp_id,
            "batch_id": batch["batch_id"],
            "project_id": req.project_id,
            "mode": req.mode.value,
            "variant_count": len(tasks),
            "task_ids": batch["task_ids"],
        }

    def summarize_tasks(self, tasks: List[Dict[str, Any]]) -> Tuple[str, BatchStatusSummary]:
        counts = {s.value: 0 for s in TaskStatus}
        cache_hits = 0
        for t in tasks:
            counts[t["status"]] = counts.get(t["status"], 0) + 1
            if t.get("cache_hit"):
                cache_hits += 1

        total = len(tasks)
        if counts["running"] > 0:
            overall = "running"
        elif counts["queued"] > 0:
            overall = "queued"
        elif total > 0 and counts["canceled"] == total:
            overall = "canceled"
        elif counts["failed"] > 0:
            overall = "partial_failed"
        else:
            overall = "completed"

        summary = BatchStatusSummary(
            total=total,
            queued=counts["queued"],
            running=counts["running"],
            succeeded=counts["succeeded"],
            failed=counts["failed"],
            canceled=counts["canceled"],
            cache_hits=cache_hits,
        )
        return overall, summary

    def get_batch_status(self, batch_id: str) -> Optional[Dict[str, Any]]:
        meta = self.redis.hgetall(f"batch:{batch_id}")
        if not meta:
            return None
        task_ids = self.redis.lrange(f"batch:{batch_id}:tasks", 0, -1)
        tasks = [t for tid in task_ids if (t := self.get_task(tid)) is not None]
        overall, summary = self.summarize_tasks(tasks)
        return {
            "batch_id": batch_id,
            "project_id": meta["project_id"],
            "priority": meta["priority"],
            "status": overall,
            "summary": summary,
            "tasks": tasks,
        }

    def get_experiment_raw(self, exp_id: str) -> Optional[Dict[str, Any]]:
        meta = self.redis.hgetall(f"exp:{exp_id}")
        if not meta:
            return None
        return meta

    def set_experiment_grid(self, exp_id: str, grid_asset_id: str) -> None:
        self.redis.hset(f"exp:{exp_id}", "comparison_grid_id", grid_asset_id)

    def complete_task(
        self,
        task_id: str,
        *,
        output_asset_id: str,
        infer_sec: float,
        peak_vram_gb: float,
        contact_sheet_id: Optional[str] = None,
        extra_outputs: Optional[Dict[str, Any]] = None,
        gpu_id: Optional[int] = None,
        write_cache: bool = True,
    ) -> Optional[Dict[str, Any]]:
        task = self.get_task(task_id)
        if task is None:
            return None
        now_ts = time.time()
        resolved_gpu = gpu_id if gpu_id is not None else task.get("gpu_id")
        self._write_task_hash(
            task_id,
            {
                "status": TaskStatus.SUCCEEDED.value,
                "output_asset_id": output_asset_id,
                "contact_sheet_id": contact_sheet_id or "",
                "extra_outputs": extra_outputs or {},
                "infer_sec": f"{infer_sec:.4f}",
                "peak_vram_gb": f"{peak_vram_gb:.4f}",
                "finished_at": str(now_ts),
                "error": "",
            },
        )
        self.redis.srem("tasks:running", task_id)
        if resolved_gpu is not None:
            self.redis.hincrby(f"worker:stats:gpu:{resolved_gpu}", "completed_tasks", 1)
            self.redis.hset(
                f"worker:stats:gpu:{resolved_gpu}",
                mapping={
                    "last_infer_sec": f"{infer_sec:.4f}",
                    "last_peak_vram_gb": f"{peak_vram_gb:.4f}",
                },
            )
        if write_cache and task.get("cache_key"):
            self.storage.set_cache(
                task["cache_key"],
                {
                    "output_asset_id": output_asset_id,
                    "contact_sheet_id": contact_sheet_id,
                    "extra_outputs": extra_outputs or {},
                    "model_id": task["model_id"],
                    "model_rev": task.get("model_rev", "v1"),
                    "cached_at": now_ts,
                },
            )
        updated = self.get_task(task_id)
        if updated is not None:
            self._audit_task(updated)
        return updated

    def fail_task(
        self,
        task_id: str,
        *,
        error: str,
        infer_sec: Optional[float] = None,
        peak_vram_gb: Optional[float] = None,
        gpu_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        task = self.get_task(task_id)
        if task is None:
            return None
        now_ts = time.time()
        resolved_gpu = gpu_id if gpu_id is not None else task.get("gpu_id")
        patch: Dict[str, Any] = {
            "status": TaskStatus.FAILED.value,
            "error": error[:1000],
            "finished_at": str(now_ts),
        }
        if infer_sec is not None:
            patch["infer_sec"] = f"{infer_sec:.4f}"
        if peak_vram_gb is not None:
            patch["peak_vram_gb"] = f"{peak_vram_gb:.4f}"
        self._write_task_hash(task_id, patch)
        self.redis.srem("tasks:running", task_id)
        if resolved_gpu is not None:
            self.redis.hincrby(f"worker:stats:gpu:{resolved_gpu}", "failed_tasks", 1)
        updated = self.get_task(task_id)
        if updated is not None:
            self._audit_task(updated)
        return updated

    def cancel_task(self, task_id: str) -> Optional[bool]:
        """Cancel a single queued task.

        Returns ``None`` if the task does not exist, ``True`` if transitioned to canceled,
        or ``False`` if the task is already running or in a terminal state.
        """
        if not self.redis.exists(f"task:{task_id}"):
            return None
        status = self.redis.hget(f"task:{task_id}", "status")
        if status != TaskStatus.QUEUED.value:
            return False
        now_ts = time.time()
        self.redis.hset(
            f"task:{task_id}",
            mapping={"status": TaskStatus.CANCELED.value, "finished_at": str(now_ts)},
        )
        task = self.get_task(task_id)
        if task is not None:
            self._audit_task(task)
        return True

    def list_tasks(
        self,
        *,
        project_ids: Optional[List[str]] = None,
        task_types: Optional[set] = None,
        limit: int = 50,
        order: str = "desc",
    ) -> List[Dict[str, Any]]:
        """List tasks across specified projects (or all active projects when ``None``)."""
        if project_ids is None:
            target_projects = sorted(self.redis.smembers("projects:active"))
        else:
            target_projects = list(project_ids)
        items: List[Dict[str, Any]] = []
        for pid in target_projects:
            for tid in self.redis.lrange(f"project:{pid}:tasks", 0, -1):
                task = self.get_task(tid)
                if task is None:
                    continue
                if task_types and task.get("task_type") not in task_types:
                    continue
                items.append(task)
        items.sort(key=lambda t: float(t.get("created_at") or 0.0), reverse=(order != "asc"))
        return items[: max(1, min(limit, 200))]

    def cancel_batch(self, batch_id: str) -> Optional[int]:
        if not self.redis.exists(f"batch:{batch_id}"):
            return None
        task_ids = self.redis.lrange(f"batch:{batch_id}:tasks", 0, -1)
        canceled = 0
        now_ts = time.time()
        for tid in task_ids:
            status = self.redis.hget(f"task:{tid}", "status")
            if status == TaskStatus.QUEUED.value:
                self.redis.hset(
                    f"task:{tid}",
                    mapping={"status": TaskStatus.CANCELED.value, "finished_at": str(now_ts)},
                )
                canceled += 1
                task = self.get_task(tid)
                if task is not None:
                    self._audit_task(task)
        return canceled

    def cancel_project(self, project_id: str) -> int:
        task_ids = self.redis.lrange(f"project:{project_id}:tasks", 0, -1)
        canceled = 0
        now_ts = time.time()
        for tid in task_ids:
            status = self.redis.hget(f"task:{tid}", "status")
            if status == TaskStatus.QUEUED.value:
                self.redis.hset(
                    f"task:{tid}",
                    mapping={"status": TaskStatus.CANCELED.value, "finished_at": str(now_ts)},
                )
                canceled += 1
                task = self.get_task(tid)
                if task is not None:
                    self._audit_task(task)
        return canceled

    def record_heartbeat(
        self,
        *,
        gpu_id: int,
        pool: str,
        model_id: str,
        status: str,
        current_task_id: Optional[str] = None,
        current_project_id: Optional[str] = None,
        vram_used_gb: Optional[float] = None,
        vram_total_gb: Optional[float] = None,
        peak_vram_gb: Optional[float] = None,
    ) -> None:
        key = f"worker:gpu:{gpu_id}"
        self.redis.hset(
            key,
            mapping={
                "gpu_id": str(gpu_id),
                "pool": pool,
                "model_id": model_id,
                "status": status,
                "current_task_id": current_task_id or "",
                "current_project_id": current_project_id or "",
                "vram_used_gb": "" if vram_used_gb is None else f"{vram_used_gb:.2f}",
                "vram_total_gb": "" if vram_total_gb is None else f"{vram_total_gb:.2f}",
                "peak_vram_gb": "" if peak_vram_gb is None else f"{peak_vram_gb:.2f}",
                "ts": f"{time.time():.4f}",
            },
        )
        self.redis.expire(key, self.settings.heartbeat_ttl_sec)

    def reap_stale_workers(self) -> List[str]:
        """Fail any running tasks whose assigned GPU worker heartbeat expired."""
        running_ids = list(self.redis.smembers("tasks:running"))
        reaped: List[str] = []
        for tid in running_ids:
            task = self.get_task(tid)
            if task is None:
                self.redis.srem("tasks:running", tid)
                continue
            if task["status"] != TaskStatus.RUNNING.value:
                self.redis.srem("tasks:running", tid)
                continue
            gpu_id = task.get("gpu_id")
            if gpu_id is None:
                continue
            if not self.redis.exists(f"worker:gpu:{gpu_id}"):
                self.fail_task(
                    tid,
                    error=f"worker_heartbeat_lost (gpu_id={gpu_id})",
                    gpu_id=gpu_id,
                )
                reaped.append(tid)
        return reaped

    def get_queue_depths(self) -> Dict[str, Dict[str, Any]]:
        """Return queued depths per pool and priority across all known projects."""
        projects = list(self.redis.smembers("projects:active"))
        result: Dict[str, Dict[str, Any]] = {}
        for pool in self.settings.pool_names():
            by_prio: Dict[str, int] = {}
            total = 0
            for prio in self.settings.priorities:
                depth = 0
                for pid in projects:
                    q_key = self._queue_key(pool, prio, pid)
                    for tid in self.redis.lrange(q_key, 0, -1):
                        if self.redis.hget(f"task:{tid}", "status") == TaskStatus.QUEUED.value:
                            depth += 1
                by_prio[prio] = depth
                total += depth
            result[pool] = {"total_queued": total, "by_priority": by_prio}
        return result

    def get_gpu_statuses(self) -> List[Dict[str, Any]]:
        now_ts = time.time()
        gpus: List[Dict[str, Any]] = []
        for card in self.settings.cards:
            pool_cfg = self.settings.pools[card.pool]
            hb = self.redis.hgetall(f"worker:gpu:{card.gpu_id}")
            stats = self.redis.hgetall(f"worker:stats:gpu:{card.gpu_id}")
            if hb:
                hb_ts = _safe_float(hb.get("ts"))
                age = max(0.0, now_ts - hb_ts) if hb_ts is not None else None
                hb_status = hb.get("status", "online")
                status = "busy" if hb.get("current_task_id") else hb_status
                gpus.append(
                    {
                        "gpu_id": card.gpu_id,
                        "pool": hb.get("pool") or card.pool,
                        "expected_model_id": pool_cfg.default_model_id,
                        "model_id": hb.get("model_id") or pool_cfg.default_model_id,
                        "status": status,
                        "current_task_id": hb.get("current_task_id") or None,
                        "current_project_id": hb.get("current_project_id") or None,
                        "vram_used_gb": _safe_float(hb.get("vram_used_gb")),
                        "vram_total_gb": _safe_float(hb.get("vram_total_gb")),
                        "peak_vram_gb": _safe_float(hb.get("peak_vram_gb")) or _safe_float(stats.get("last_peak_vram_gb")),
                        "heartbeat_age_sec": round(age, 2) if age is not None else None,
                        "completed_tasks": _safe_int(stats.get("completed_tasks")) or 0,
                        "failed_tasks": _safe_int(stats.get("failed_tasks")) or 0,
                    }
                )
            else:
                gpus.append(
                    {
                        "gpu_id": card.gpu_id,
                        "pool": card.pool,
                        "expected_model_id": pool_cfg.default_model_id,
                        "model_id": None,
                        "status": "offline",
                        "current_task_id": None,
                        "current_project_id": None,
                        "vram_used_gb": None,
                        "vram_total_gb": None,
                        "peak_vram_gb": _safe_float(stats.get("last_peak_vram_gb")),
                        "heartbeat_age_sec": None,
                        "completed_tasks": _safe_int(stats.get("completed_tasks")) or 0,
                        "failed_tasks": _safe_int(stats.get("failed_tasks")) or 0,
                    }
                )
        return gpus

    def get_projects_summary(self) -> Dict[str, Any]:
        projects = sorted(self.redis.smembers("projects:active"))
        total_gpus = len(self.settings.cards)

        # Map running GPU counts per project from active running tasks.
        running_by_project: Dict[str, int] = {}
        for tid in self.redis.smembers("tasks:running"):
            raw = self.redis.hgetall(f"task:{tid}")
            if raw and raw.get("status") == TaskStatus.RUNNING.value:
                pid = raw.get("project_id", "")
                running_by_project[pid] = running_by_project.get(pid, 0) + 1

        active_gpu_count = sum(running_by_project.values())
        items: List[Dict[str, Any]] = []
        for pid in projects:
            task_ids = self.redis.lrange(f"project:{pid}:tasks", 0, -1)
            queued_by_prio = {p: 0 for p in self.settings.priorities}
            succeeded = 0
            failed = 0
            canceled = 0
            for tid in task_ids:
                raw = self.redis.hmget(f"task:{tid}", ["status", "priority"])
                st, prio = raw[0], raw[1]
                if st == TaskStatus.QUEUED.value:
                    queued_by_prio[prio] = queued_by_prio.get(prio, 0) + 1
                elif st == TaskStatus.SUCCEEDED.value:
                    succeeded += 1
                elif st == TaskStatus.FAILED.value:
                    failed += 1
                elif st == TaskStatus.CANCELED.value:
                    canceled += 1

            queued_total = sum(queued_by_prio.values())
            running = running_by_project.get(pid, 0)
            total = len(task_ids)
            denom = max(total - canceled, 0)
            completion_rate = round((succeeded / denom) * 100.0, 1) if denom > 0 else 0.0
            share = round((running / total_gpus) * 100.0, 1) if total_gpus > 0 else 0.0
            items.append(
                {
                    "project_id": pid,
                    "queued_tasks": queued_total,
                    "queued_by_priority": queued_by_prio,
                    "running_tasks": running,
                    "occupied_gpus": running,
                    "gpu_share_pct": share,
                    "total_submitted": total,
                    "succeeded": succeeded,
                    "failed": failed,
                    "canceled": canceled,
                    "completion_rate": completion_rate,
                }
            )
        return {
            "active_gpu_count": active_gpu_count,
            "total_gpus": total_gpus,
            "projects": items,
        }
