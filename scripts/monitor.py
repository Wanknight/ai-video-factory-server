#!/usr/bin/env python3
"""Lightweight terminal monitoring, CSV exporter, and alert checker for Video Factory."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Any, Dict, List

import httpx


def _build_headers(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _fetch(client: httpx.Client, base_url: str, path: str, headers: Dict[str, str]) -> Any:
    resp = client.get(f"{base_url.rstrip('/')}{path}", headers=headers)
    resp.raise_for_status()
    return resp.json()


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def render_snapshot(sys_data: Dict[str, Any], proj_data: Dict[str, Any], metrics: Dict[str, Any]) -> str:
    lines: List[str] = []
    ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(sys_data.get("timestamp", time.time())))
    total_queued = sum(p.get("total_queued", 0) for p in sys_data.get("pools", []))

    lines.append(
        f"[Video Factory] {ts_str} | profile={sys_data['profile']} | "
        f"GPUs online={sys_data['online_gpus']} busy={sys_data['busy_gpus']} offline={sys_data['offline_gpus']} | "
        f"queued={total_queued} | disk_free={sys_data['disk_free_gb']:.1f} GB"
    )
    lines.append("-" * 100)
    lines.append(f"{'GPU':<5} {'POOL':<13} {'MODEL':<16} {'STATUS':<8} {'VRAM(GB)':<14} {'PEAK':<7} {'OK/ERR':<8} {'TASK'}")
    for g in sys_data.get("gpus", []):
        vram = f"{_fmt_num(g.get('vram_used_gb'), 1)}/{_fmt_num(g.get('vram_total_gb'), 0)}"
        ok_err = f"{g.get('completed_tasks', 0)}/{g.get('failed_tasks', 0)}"
        lines.append(
            f"{g['gpu_id']:<5} {g['pool']:<13} {(g.get('model_id') or g['expected_model_id']):<16} "
            f"{g['status']:<8} {vram:<14} {_fmt_num(g.get('peak_vram_gb'), 1):<7} {ok_err:<8} "
            f"{g.get('current_task_id') or '-'}"
        )

    lines.append("-" * 100)
    lines.append(f"{'POOL':<13} {'TOTAL':<7} {'P0':<5} {'P1':<5} {'P2':<5} {'ONLINE/TOT'}")
    for p in sys_data.get("pools", []):
        bp = p.get("by_priority", {})
        lines.append(
            f"{p['pool']:<13} {p['total_queued']:<7} {bp.get('P0', 0):<5} {bp.get('P1', 0):<5} "
            f"{bp.get('P2', 0):<5} {p['online_gpus']}/{p['total_gpus']}"
        )

    if proj_data.get("projects"):
        lines.append("-" * 100)
        lines.append(f"{'PROJECT':<24} {'QUEUED':<8} {'RUN_GPU':<8} {'SHARE%':<8} {'DONE%':<8} {'OK/ERR/CAN'}")
        for pr in proj_data["projects"]:
            stats = f"{pr['succeeded']}/{pr['failed']}/{pr['canceled']}"
            lines.append(
                f"{pr['project_id']:<24} {pr['queued_tasks']:<8} {pr['occupied_gpus']:<8} "
                f"{pr['gpu_share_pct']:<8.1f} {pr['completion_rate']:<8.1f} {stats}"
            )

    if metrics.get("by_model"):
        lines.append("-" * 100)
        lines.append(
            f"{'MODEL':<16} {'TASKS':<7} {'OK%':<7} {'HIT%':<7} "
            f"{'WAIT(avg/p95)':<15} {'INFER(avg/p95)':<16} {'VRAM(avg/max)'}"
        )
        for m in metrics["by_model"]:
            wait_s = f"{_fmt_num(m.get('queue_wait_sec_avg'))}/{_fmt_num(m.get('queue_wait_sec_p95'))}"
            inf_s = f"{_fmt_num(m.get('infer_sec_avg'))}/{_fmt_num(m.get('infer_sec_p95'))}"
            vram_s = f"{_fmt_num(m.get('peak_vram_gb_avg'))}/{_fmt_num(m.get('peak_vram_gb_max'))}"
            lines.append(
                f"{m['model_id']:<16} {m['task_count']:<7} {m['success_rate']:<7.1f} {m['cache_hit_rate']:<7.1f} "
                f"{wait_s:<15} {inf_s:<16} {vram_s}"
            )

    return "\n".join(lines)


def export_model_metrics_csv(metrics: Dict[str, Any], output_path: str) -> None:
    fieldnames = [
        "model_id",
        "pool",
        "task_count",
        "succeeded",
        "failed",
        "canceled",
        "success_rate",
        "cache_hit_count",
        "cache_hit_rate",
        "queue_wait_sec_avg",
        "queue_wait_sec_p95",
        "infer_sec_avg",
        "infer_sec_p95",
        "peak_vram_gb_avg",
        "peak_vram_gb_max",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics.get("by_model", []):
            writer.writerow({k: row.get(k) for k in fieldnames})


def evaluate_alerts(
    sys_data: Dict[str, Any],
    *,
    min_disk_free_gb: float,
    max_queue_depth: int,
    max_offline_gpus: int,
) -> List[str]:
    alerts: List[str] = []
    if sys_data.get("disk_free_gb", 0.0) < min_disk_free_gb:
        alerts.append(
            f"LOW_DISK: disk_free_gb={sys_data['disk_free_gb']:.1f} < {min_disk_free_gb:.1f}"
        )
    if sys_data.get("offline_gpus", 0) > max_offline_gpus:
        alerts.append(
            f"OFFLINE_GPUS: offline={sys_data['offline_gpus']} > {max_offline_gpus}"
        )
    total_queued = sum(p.get("total_queued", 0) for p in sys_data.get("pools", []))
    if total_queued > max_queue_depth:
        alerts.append(f"HIGH_QUEUE_DEPTH: total_queued={total_queued} > {max_queue_depth}")
    return alerts


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Video Factory terminal monitor & exporter")
    parser.add_argument("--url", default=os.getenv("VF_SERVER_URL", "http://127.0.0.1:8000"), help="Gateway URL")
    parser.add_argument("--token", default=os.getenv("VF_API_TOKEN", ""), help="Optional Bearer token")
    parser.add_argument("--window-hours", type=float, default=24.0, help="Metrics time window in hours")
    parser.add_argument("--watch", type=float, default=0.0, help="Refresh interval in seconds (0 = single shot)")
    parser.add_argument("--export", default="", help="Write per-model metrics summary to CSV path")
    parser.add_argument("--check-alerts", action="store_true", help="Exit non-zero if thresholds are violated")
    parser.add_argument("--min-disk-gb", type=float, default=100.0)
    parser.add_argument("--max-queue", type=int, default=200)
    parser.add_argument("--max-offline-gpus", type=int, default=0)
    args = parser.parse_args(argv)

    headers = _build_headers(args.token)
    with httpx.Client(timeout=15.0) as client:
        while True:
            sys_data = _fetch(client, args.url, "/v1/system/status", headers)
            proj_data = _fetch(client, args.url, "/v1/projects", headers)
            metrics = _fetch(
                client,
                args.url,
                f"/v1/metrics/models?window_hours={args.window_hours}&recent_limit=0",
                headers,
            )
            if args.watch > 0:
                print("\033[2J\033[H", end="")
            print(render_snapshot(sys_data, proj_data, metrics))

            if args.export:
                export_model_metrics_csv(metrics, args.export)
                print(f"[exported] {args.export}")

            if args.check_alerts:
                alerts = evaluate_alerts(
                    sys_data,
                    min_disk_free_gb=args.min_disk_gb,
                    max_queue_depth=args.max_queue,
                    max_offline_gpus=args.max_offline_gpus,
                )
                if alerts:
                    for a in alerts:
                        print(f"[ALERT] {a}", file=sys.stderr)
                    return 2

            if args.watch <= 0:
                return 0
            time.sleep(args.watch)


if __name__ == "__main__":
    raise SystemExit(main())
