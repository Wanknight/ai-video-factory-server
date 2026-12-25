"""Model/project metrics aggregation from audit/tasks.jsonl and Prometheus text exporter."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Settings
from .scheduler import FairScheduler


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 4)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 4)


def _avg(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _read_audit_records(audit_path: Path, window_hours: float) -> List[Dict[str, Any]]:
    if not audit_path.exists():
        return []
    cutoff = time.time() - (window_hours * 3600.0) if window_hours > 0 else 0.0
    records: List[Dict[str, Any]] = []
    with open(audit_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = float(rec.get("ts") or 0.0)
            if ts >= cutoff:
                records.append(rec)
    return records


def compute_model_metrics(
    settings: Settings,
    *,
    window_hours: Optional[float] = None,
    recent_limit: int = 30,
) -> Dict[str, Any]:
    win = float(settings.default_window_hours if window_hours is None else window_hours)
    records = _read_audit_records(settings.audit_log_path, win)

    by_model_raw: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    by_proj_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in records:
        key = (str(rec.get("model_id") or "unknown"), str(rec.get("pool") or "unknown"))
        by_model_raw[key].append(rec)
        by_proj_raw[str(rec.get("project_id") or "unknown")].append(rec)

    by_model: List[Dict[str, Any]] = []
    for (model_id, pool), items in sorted(by_model_raw.items()):
        succeeded = sum(1 for x in items if x.get("status") == "succeeded")
        failed = sum(1 for x in items if x.get("status") == "failed")
        canceled = sum(1 for x in items if x.get("status") == "canceled")
        cache_hits = sum(1 for x in items if x.get("cache_hit"))
        total = len(items)
        denom = succeeded + failed
        success_rate = round((succeeded / denom) * 100.0, 2) if denom > 0 else 0.0
        cache_hit_rate = round((cache_hits / total) * 100.0, 2) if total > 0 else 0.0

        waits = [float(x["queue_wait_sec"]) for x in items if x.get("queue_wait_sec") is not None and not x.get("cache_hit")]
        infers = [float(x["infer_sec"]) for x in items if x.get("infer_sec") is not None and not x.get("cache_hit") and x.get("status") == "succeeded"]
        vrams = [float(x["peak_vram_gb"]) for x in items if x.get("peak_vram_gb") is not None and not x.get("cache_hit") and float(x["peak_vram_gb"]) > 0]
        errors = [str(x["error"]) for x in reversed(items) if x.get("error")][:5]

        by_model.append(
            {
                "model_id": model_id,
                "pool": pool,
                "task_count": total,
                "succeeded": succeeded,
                "failed": failed,
                "canceled": canceled,
                "success_rate": success_rate,
                "cache_hit_count": cache_hits,
                "cache_hit_rate": cache_hit_rate,
                "queue_wait_sec_avg": _avg(waits),
                "queue_wait_sec_p95": _percentile(waits, 0.95),
                "infer_sec_avg": _avg(infers),
                "infer_sec_p95": _percentile(infers, 0.95),
                "peak_vram_gb_avg": _avg(vrams),
                "peak_vram_gb_max": round(max(vrams), 4) if vrams else None,
                "recent_errors": errors,
            }
        )

    by_project: List[Dict[str, Any]] = []
    for project_id, items in sorted(by_proj_raw.items()):
        succeeded = sum(1 for x in items if x.get("status") == "succeeded")
        failed = sum(1 for x in items if x.get("status") == "failed")
        canceled = sum(1 for x in items if x.get("status") == "canceled")
        cache_hits = sum(1 for x in items if x.get("cache_hit"))
        total_infer = sum(float(x.get("infer_sec") or 0.0) for x in items if not x.get("cache_hit"))
        by_project.append(
            {
                "project_id": project_id,
                "task_count": len(items),
                "succeeded": succeeded,
                "failed": failed,
                "canceled": canceled,
                "cache_hit_count": cache_hits,
                "total_infer_sec": round(total_infer, 2),
            }
        )

    recent_tasks = list(reversed(records[-recent_limit:]))
    return {
        "window_hours": win,
        "total_records": len(records),
        "by_model": by_model,
        "by_project": by_project,
        "recent_tasks": recent_tasks,
    }


def _prom_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_prometheus_metrics(
    settings: Settings,
    scheduler: FairScheduler,
    disk_stats: Dict[str, float],
    *,
    window_hours: Optional[float] = None,
) -> str:
    """Export cluster, queue, GPU, and per-model metrics in Prometheus plain-text format."""
    lines: List[str] = []

    gpus = scheduler.get_gpu_statuses()
    depths = scheduler.get_queue_depths()
    model_metrics = compute_model_metrics(settings, window_hours=window_hours, recent_limit=0)

    online = sum(1 for g in gpus if g["status"] in {"online", "busy"})
    busy = sum(1 for g in gpus if g["status"] == "busy")
    offline = sum(1 for g in gpus if g["status"] == "offline")

    lines += [
        "# HELP vf_gpus_total Total configured GPU cards in active profile.",
        "# TYPE vf_gpus_total gauge",
        f'vf_gpus_total{{profile="{_prom_escape(settings.active_profile)}"}} {len(gpus)}',
        "# HELP vf_gpus_online Online (idle or busy) GPU cards.",
        "# TYPE vf_gpus_online gauge",
        f"vf_gpus_online {online}",
        "# HELP vf_gpus_busy Busy GPU cards running tasks.",
        "# TYPE vf_gpus_busy gauge",
        f"vf_gpus_busy {busy}",
        "# HELP vf_gpus_offline Offline GPU cards (missing heartbeat).",
        "# TYPE vf_gpus_offline gauge",
        f"vf_gpus_offline {offline}",
        "# HELP vf_disk_free_gb Free disk space on workspace mount in GiB.",
        "# TYPE vf_disk_free_gb gauge",
        f'vf_disk_free_gb {disk_stats["disk_free_gb"]:.2f}',
        "# HELP vf_disk_used_gb Used disk space on workspace mount in GiB.",
        "# TYPE vf_disk_used_gb gauge",
        f'vf_disk_used_gb {disk_stats["disk_used_gb"]:.2f}',
    ]

    lines += [
        "# HELP vf_gpu_status GPU status (1=online/idle, 2=busy, 0=offline).",
        "# TYPE vf_gpu_status gauge",
        "# HELP vf_gpu_vram_used_gb Reported GPU VRAM used in GiB.",
        "# TYPE vf_gpu_vram_used_gb gauge",
        "# HELP vf_gpu_peak_vram_gb Reported GPU peak VRAM in GiB.",
        "# TYPE vf_gpu_peak_vram_gb gauge",
        "# HELP vf_gpu_completed_tasks_total Cumulative completed tasks per GPU.",
        "# TYPE vf_gpu_completed_tasks_total counter",
        "# HELP vf_gpu_failed_tasks_total Cumulative failed tasks per GPU.",
        "# TYPE vf_gpu_failed_tasks_total counter",
    ]
    for g in gpus:
        labels = f'gpu_id="{g["gpu_id"]}",pool="{_prom_escape(g["pool"])}",model_id="{_prom_escape(g["model_id"] or g["expected_model_id"])}"'
        code = 2 if g["status"] == "busy" else (1 if g["status"] == "online" else 0)
        lines.append(f"vf_gpu_status{{{labels}}} {code}")
        if g["vram_used_gb"] is not None:
            lines.append(f"vf_gpu_vram_used_gb{{{labels}}} {g['vram_used_gb']:.2f}")
        if g["peak_vram_gb"] is not None:
            lines.append(f"vf_gpu_peak_vram_gb{{{labels}}} {g['peak_vram_gb']:.2f}")
        lines.append(f"vf_gpu_completed_tasks_total{{{labels}}} {g['completed_tasks']}")
        lines.append(f"vf_gpu_failed_tasks_total{{{labels}}} {g['failed_tasks']}")

    lines += [
        "# HELP vf_queue_depth Queued task count per pool and priority.",
        "# TYPE vf_queue_depth gauge",
    ]
    for pool, info in sorted(depths.items()):
        for prio, count in info["by_priority"].items():
            lines.append(f'vf_queue_depth{{pool="{_prom_escape(pool)}",priority="{_prom_escape(prio)}"}} {count}')

    lines += [
        "# HELP vf_model_tasks_total Tasks recorded in audit window per model and status.",
        "# TYPE vf_model_tasks_total gauge",
        "# HELP vf_model_cache_hit_rate Cache hit percentage in audit window.",
        "# TYPE vf_model_cache_hit_rate gauge",
        "# HELP vf_model_success_rate Success percentage in audit window.",
        "# TYPE vf_model_success_rate gauge",
        "# HELP vf_model_infer_sec_avg Average inference latency in seconds.",
        "# TYPE vf_model_infer_sec_avg gauge",
        "# HELP vf_model_infer_sec_p95 P95 inference latency in seconds.",
        "# TYPE vf_model_infer_sec_p95 gauge",
        "# HELP vf_model_queue_wait_sec_avg Average queue wait latency in seconds.",
        "# TYPE vf_model_queue_wait_sec_avg gauge",
        "# HELP vf_model_peak_vram_gb_max Max peak VRAM observed in GiB.",
        "# TYPE vf_model_peak_vram_gb_max gauge",
    ]
    for m in model_metrics["by_model"]:
        base = f'model_id="{_prom_escape(m["model_id"])}",pool="{_prom_escape(m["pool"])}"'
        lines.append(f'vf_model_tasks_total{{{base},status="succeeded"}} {m["succeeded"]}')
        lines.append(f'vf_model_tasks_total{{{base},status="failed"}} {m["failed"]}')
        lines.append(f'vf_model_tasks_total{{{base},status="canceled"}} {m["canceled"]}')
        lines.append(f"vf_model_cache_hit_rate{{{base}}} {m['cache_hit_rate']:.2f}")
        lines.append(f"vf_model_success_rate{{{base}}} {m['success_rate']:.2f}")
        if m["infer_sec_avg"] is not None:
            lines.append(f"vf_model_infer_sec_avg{{{base}}} {m['infer_sec_avg']:.4f}")
        if m["infer_sec_p95"] is not None:
            lines.append(f"vf_model_infer_sec_p95{{{base}}} {m['infer_sec_p95']:.4f}")
        if m["queue_wait_sec_avg"] is not None:
            lines.append(f"vf_model_queue_wait_sec_avg{{{base}}} {m['queue_wait_sec_avg']:.4f}")
        if m["peak_vram_gb_max"] is not None:
            lines.append(f"vf_model_peak_vram_gb_max{{{base}}} {m['peak_vram_gb_max']:.4f}")

    return "\n".join(lines) + "\n"
