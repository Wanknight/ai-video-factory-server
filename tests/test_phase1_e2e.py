"""Phase 1 comprehensive unit & end-to-end tests (gateway + Lua scheduler + monitoring + red lines)."""

from __future__ import annotations

import csv
import io
import json
import py_compile
import re
import sys
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient
from PIL import Image

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gateway.config import load_settings
from gateway.main import create_app
from gateway.schemas import Priority
from postproc.contact_sheet import find_ffmpeg_bin
from scripts import monitor as monitor_cli
from tests.mock_worker import MockWorkerPool


def _make_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_env: dict | None = None):
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    # These end-to-end cases drive cross-model sweeps (wan22 + ltx25 + h3), which only
    # have worker cards under the `arena` layout. Say so explicitly instead of depending
    # on whichever profile the shipped config happens to default to.
    monkeypatch.setenv("VF_POOL_PROFILE", "arena")
    monkeypatch.delenv("VF_API_TOKEN", raising=False)
    monkeypatch.delenv("VF_API_TOKENS", raising=False)
    monkeypatch.delenv("VF_PUBLIC_BASE_URL", raising=False)
    monkeypatch.delenv("VF_TRUSTED_PROXIES", raising=False)
    for k, v in (extra_env or {}).items():
        monkeypatch.setenv(k, v)

    settings = load_settings()
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(settings=settings, redis_client=fake_r, enable_reaper=False)
    client = TestClient(app)
    workers = MockWorkerPool(app.state.scheduler, app.state.storage, tmp_path / "mock_media")
    return settings, fake_r, app, client, workers


def _sample_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (12, 120, 220)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Environment Red Lines & Syntax Verification
# ---------------------------------------------------------------------------


def test_red_lines_no_forbidden_packages():
    forbidden = ["torch", "flash_attn", "flash-attn", "sglang", "vllm", "xformers", "sageattention", "ltx-kernels", "ltx_kernels"]

    req_text = (SERVER_DIR / "requirements.txt").read_text(encoding="utf-8")
    active_req_lines = [ln.strip().lower() for ln in req_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    for pkg in forbidden:
        for line in active_req_lines:
            name = re.split(r"[<>=!~\[\s]", line, maxsplit=1)[0]
            assert name != pkg, f"Forbidden package '{pkg}' found in requirements.txt line: {line}"

    dockerfile_text = (SERVER_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM docker.io/library/asllm:2.2.1-pytorch2.13.0-ubuntu24.04-sail2.2.0-cuda13.0-sglang0.5.22-vllm0.27.0-py312" in dockerfile_text
    # Ensure no pip install command installs any forbidden package.
    for ln in dockerfile_text.splitlines():
        s = ln.strip().lower()
        if s.startswith("#") or "pip install" not in s:
            continue
        for pkg in forbidden:
            assert pkg not in s, f"Forbidden package '{pkg}' installed in Dockerfile line: {ln}"


def test_all_python_files_compile():
    py_files = list(SERVER_DIR.rglob("*.py"))
    assert py_files
    for fp in py_files:
        py_compile.compile(str(fp), doraise=True)


# ---------------------------------------------------------------------------
# 2. Lua Fair Round-Robin + Priority + Canceled Skip + Heartbeat Reaper
# ---------------------------------------------------------------------------


def test_lua_scheduler_priority_and_fair_round_robin(tmp_path, monkeypatch):
    _, _, app, _, _ = _make_env(tmp_path, monkeypatch)
    sched = app.state.scheduler

    b_a = sched.submit_batch(
        project_id="proj_A",
        priority=Priority.P1,
        use_cache=False,
        tasks=[{"task_type": "i2v", "model_id": "wan22", "prompt": f"a{i}"} for i in range(3)],
        owner="alice",
        source_ip="10.0.0.1",
    )
    b_b = sched.submit_batch(
        project_id="proj_B",
        priority=Priority.P1,
        use_cache=False,
        tasks=[{"task_type": "i2v", "model_id": "wan22", "prompt": f"b{i}"} for i in range(3)],
        owner="bob",
        source_ip="10.0.0.2",
    )
    sched.submit_batch(
        project_id="proj_LOW",
        priority=Priority.P2,
        use_cache=False,
        tasks=[{"task_type": "i2v", "model_id": "wan22", "prompt": "low"}],
        owner="eval",
        source_ip="10.0.0.3",
    )
    sched.submit_batch(
        project_id="proj_URGENT",
        priority=Priority.P0,
        use_cache=False,
        tasks=[{"task_type": "i2v", "model_id": "wan22", "prompt": "urgent"}],
        owner="hitl",
        source_ip="10.0.0.4",
    )

    # Cancel first two tasks of proj_A so Lua must skip consecutive canceled tasks.
    app.state.redis.hset(f"task:{b_a['task_ids'][0]}", "status", "canceled")
    app.state.redis.hset(f"task:{b_a['task_ids'][1]}", "status", "canceled")

    order = []
    while True:
        t = sched.dequeue_task("video_wan22", gpu_id=0)
        if t is None:
            break
        order.append((t["project_id"], t["priority"], t["prompt"]))

    # P0 first, then P1 alternating A/B (skipping canceled a0, a1 -> picks a2), then P2 last.
    assert order[0] == ("proj_URGENT", "P0", "urgent")
    assert order[1] == ("proj_A", "P1", "a2")
    assert order[2] == ("proj_B", "P1", "b0")
    assert order[3] == ("proj_B", "P1", "b1")
    assert order[4] == ("proj_B", "P1", "b2")
    assert order[5] == ("proj_LOW", "P2", "low")
    assert b_b["queued_count"] == 3


def test_stale_worker_heartbeat_reaper(tmp_path, monkeypatch):
    _, fake_r, app, _, _ = _make_env(tmp_path, monkeypatch)
    sched = app.state.scheduler

    sched.submit_batch(
        project_id="proj_reap",
        priority=Priority.P1,
        use_cache=False,
        tasks=[{"task_type": "gen_image", "model_id": "qwen-image", "prompt": "test"}],
        owner="alice",
        source_ip="127.0.0.1",
    )
    sched.record_heartbeat(gpu_id=14, pool="t2i", model_id="qwen-image", status="online")
    task = sched.dequeue_task("t2i", gpu_id=14)
    assert task is not None
    assert task["status"] == "running"

    # Simulate worker crash -> heartbeat key vanishes.
    fake_r.delete("worker:gpu:14")
    reaped = sched.reap_stale_workers()
    assert reaped == [task["task_id"]]

    after = sched.get_task(task["task_id"])
    assert after["status"] == "failed"
    assert "worker_heartbeat_lost" in (after["error"] or "")


# ---------------------------------------------------------------------------
# 3. Asset Dedup, HTTP Range 206, Idempotent Cache & Ghost-Hit Protection
# ---------------------------------------------------------------------------


def test_asset_dedup_range_and_cache_ghost_protection(tmp_path, monkeypatch):
    settings, _, app, client, workers = _make_env(tmp_path, monkeypatch)
    workers.register_all_heartbeats()

    png = _sample_png()
    r1 = client.post("/v1/assets/upload", files={"file": ("front.png", png, "image/png")})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["deduplicated"] is False
    assert d1["url"] == f"/v1/assets/{d1['asset_id']}"

    r2 = client.post("/v1/assets/upload", files={"file": ("front_copy.png", png, "image/png")})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["asset_id"] == d1["asset_id"]
    assert d2["deduplicated"] is True

    # HTTP Range 206
    rr = client.get(f"/v1/assets/{d1['asset_id']}", headers={"Range": "bytes=0-15"})
    assert rr.status_code == 206
    assert rr.headers["accept-ranges"] == "bytes"
    assert rr.headers["content-range"].startswith("bytes 0-15/")
    assert len(rr.content) == 16
    assert rr.content == png[:16]

    # Out-of-range -> 416
    bad_range = client.get(f"/v1/assets/{d1['asset_id']}", headers={"Range": "bytes=9999999-10000000"})
    assert bad_range.status_code == 416

    # Submit task -> worker runs -> cache populated
    sub1 = client.post(
        "/v1/batches/submit",
        json={
            "project_id": "proj_cache",
            "priority": "P1",
            "use_cache": True,
            "tasks": [
                {
                    "task_type": "gen_image",
                    "model_id": "qwen-image",
                    "input_asset_ids": [d1["asset_id"]],
                    "prompt": "clean studio background",
                    "seed": 42,
                }
            ],
        },
    ).json()
    assert sub1["queued_count"] == 1
    workers.drain_all()

    b1 = client.get(f"/v1/batches/{sub1['batch_id']}").json()
    out_id = b1["tasks"][0]["output_asset_id"]
    assert out_id is not None

    # Repeat same task with use_cache=True -> instant cache hit, zero queue
    sub2 = client.post(
        "/v1/batches/submit",
        json={
            "project_id": "proj_cache_2",
            "priority": "P1",
            "use_cache": True,
            "tasks": [
                {
                    "task_type": "gen_image",
                    "model_id": "qwen-image",
                    "input_asset_ids": [d1["asset_id"]],
                    "prompt": "clean studio background",
                    "seed": 42,
                }
            ],
        },
    ).json()
    assert sub2["cache_hit_count"] == 1
    assert sub2["queued_count"] == 0
    b2 = client.get(f"/v1/batches/{sub2['batch_id']}").json()
    assert b2["tasks"][0]["cache_hit"] is True
    assert b2["tasks"][0]["output_asset_id"] == out_id

    # Simulate deleted output file -> ghost-hit protection MUST prune cache and re-queue!
    resolved = app.state.storage.resolve_asset(out_id)
    assert resolved is not None
    resolved[0].unlink()

    sub3 = client.post(
        "/v1/batches/submit",
        json={
            "project_id": "proj_cache_3",
            "priority": "P1",
            "use_cache": True,
            "tasks": [
                {
                    "task_type": "gen_image",
                    "model_id": "qwen-image",
                    "input_asset_ids": [d1["asset_id"]],
                    "prompt": "clean studio background",
                    "seed": 42,
                }
            ],
        },
    ).json()
    assert sub3["cache_hit_count"] == 0
    assert sub3["queued_count"] == 1
    assert settings.audit_log_path.exists()


# ---------------------------------------------------------------------------
# 4. Multi-token Auth, Project Isolation & Trusted Proxy Forwarding
# ---------------------------------------------------------------------------


def test_multitoken_auth_and_project_isolation(tmp_path, monkeypatch):
    tokens_cfg = {
        "tok_admin": {"user": "admin", "role": "admin", "allowed_projects": "*"},
        "tok_alice": {"user": "alice", "role": "user", "allowed_projects": ["proj_alice"]},
    }
    settings, _, _, client, _ = _make_env(
        tmp_path,
        monkeypatch,
        extra_env={
            "VF_API_TOKENS": json.dumps(tokens_cfg),
            "VF_TRUSTED_PROXIES": "testclient",
            "VF_PUBLIC_BASE_URL": "https://vf-relay.internal:8443",
        },
    )

    assert client.get("/healthz").status_code == 200
    assert client.get("/v1/system/status").status_code == 401
    assert client.get("/v1/system/status", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # Alice uploads asset -> URL uses VF_PUBLIC_BASE_URL
    up = client.post(
        "/v1/assets/upload",
        headers={"Authorization": "Bearer tok_alice"},
        files={"file": ("x.png", _sample_png(), "image/png")},
    )
    assert up.status_code == 200
    assert up.json()["url"].startswith("https://vf-relay.internal:8443/v1/assets/")

    # Alice allowed on proj_alice, forbidden on proj_bob
    ok_sub = client.post(
        "/v1/batches/submit",
        headers={"Authorization": "Bearer tok_alice", "X-Forwarded-For": "192.168.50.88"},
        json={"project_id": "proj_alice", "tasks": [{"task_type": "gen_image", "prompt": "hi"}]},
    )
    assert ok_sub.status_code == 200

    deny_sub = client.post(
        "/v1/batches/submit",
        headers={"Authorization": "Bearer tok_alice"},
        json={"project_id": "proj_bob", "tasks": [{"task_type": "gen_image", "prompt": "hi"}]},
    )
    assert deny_sub.status_code == 403
    assert client.post("/v1/projects/proj_bob/cancel", headers={"Authorization": "Bearer tok_alice"}).status_code == 403

    # Admin can cancel Alice's queued project
    adm_cancel = client.post("/v1/projects/proj_alice/cancel", headers={"Authorization": "Bearer tok_admin"})
    assert adm_cancel.status_code == 200
    assert adm_cancel.json()["canceled_count"] == 1

    # Audit log captured forwarded IP & owner
    lines = [json.loads(ln) for ln in settings.audit_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[-1]["owner"] == "alice"
    assert lines[-1]["source_ip"] == "192.168.50.88"


# ---------------------------------------------------------------------------
# 5. End-to-End Multi-Pool Batch, Cross-Model Sweep, Contact Sheet & Monitoring
# ---------------------------------------------------------------------------


def test_e2e_sweep_visuals_dashboard_metrics_and_monitor_cli(tmp_path, monkeypatch):
    _, _, _, client, workers = _make_env(tmp_path, monkeypatch)
    workers.register_all_heartbeats()

    # 5a. Submit heterogeneous batch (edit + audio + wan22)
    b_res = client.post(
        "/v1/batches/submit",
        json={
            "project_id": "proj_e2e",
            "priority": "P1",
            "use_cache": True,
            "tasks": [
                {"task_type": "edit_image", "model_id": "edit", "prompt": "studio light"},
                {"task_type": "gen_audio", "model_id": "audio", "prompt": "三秒极速开锁"},
                {"task_type": "i2v", "model_id": "wan22", "prompt": "slow dolly in", "seed": 7},
            ],
        },
    ).json()
    assert b_res["queued_count"] == 3

    # 5b. Image AB sweep (2x2 Cartesian product = 4 variants)
    img_sweep = client.post(
        "/v1/experiments/sweep",
        json={
            "project_id": "proj_e2e",
            "mode": "ab_sweep",
            "task_type": "gen_image",
            "model_id": "qwen-image",
            "prompt": "smart lock hero shot",
            "variants": {"seed": [101, 202], "cfg": [3.5, 5.0]},
        },
    ).json()
    assert img_sweep["variant_count"] == 4

    # 5c. Cross-model video sweep routes each variant to its own pool queue!
    has_ffmpeg = find_ffmpeg_bin() is not None
    if has_ffmpeg:
        vid_sweep = client.post(
            "/v1/experiments/sweep",
            json={
                "project_id": "proj_arena",
                "mode": "ab_sweep",
                "task_type": "i2v",
                "prompt": "metallic light sweep",
                "seed": 42,
                "variants": {"model_id": ["wan22", "ltx25", "h3"]},
            },
        ).json()
        assert vid_sweep["variant_count"] == 3

    # Drain all pools via Mock Worker
    workers.drain_all()

    # Verify batch succeeded
    batch_status = client.get(f"/v1/batches/{b_res['batch_id']}").json()
    assert batch_status["status"] == "completed"
    assert batch_status["summary"]["succeeded"] == 3

    # Verify image sweep auto-generated comparison grid
    img_exp = client.get(f"/v1/experiments/{img_sweep['exp_id']}").json()
    assert img_exp["status"] == "completed"
    assert img_exp["comparison_grid_id"] is not None
    grid_bytes = client.get(f"/v1/assets/{img_exp['comparison_grid_id']}").content
    assert Image.open(io.BytesIO(grid_bytes)).size[0] > 400

    # Verify cross-model video sweep routed properly + generated 6-frame contact sheets & grid
    if has_ffmpeg:
        vid_exp = client.get(f"/v1/experiments/{vid_sweep['exp_id']}").json()
        assert vid_exp["status"] == "completed"
        pools_used = {v["pool"] for v in vid_exp["variants"]}
        assert pools_used == {"video_wan22", "video_ltx25", "video_h3"}
        assert len(vid_exp["contact_sheet_ids"]) == 3
        assert vid_exp["comparison_grid_id"] is not None
        cs_img = Image.open(io.BytesIO(client.get(f"/v1/assets/{vid_exp['contact_sheet_ids'][0]}").content))
        assert cs_img.width == 320 * 6

    # Verify batch cancel endpoint on fresh queued batch
    queued_b = client.post(
        "/v1/batches/submit",
        json={"project_id": "proj_cancel", "tasks": [{"task_type": "t2i", "prompt": "a"}, {"task_type": "t2i", "prompt": "b"}]},
    ).json()
    c_res = client.post(f"/v1/batches/{queued_b['batch_id']}/cancel").json()
    assert c_res["canceled_task_count"] == 2

    # Verify system status, projects, dashboard, JSON metrics, Prometheus plain-text export
    sys_status = client.get("/v1/system/status").json()
    assert sys_status["total_gpus"] == 16
    assert sys_status["online_gpus"] == 16
    assert sys_status["disk_free_gb"] > 0

    proj_status = client.get("/v1/projects").json()
    assert len(proj_status["projects"]) >= 2

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "Video Factory" in dash.text
    assert "cdn." not in dash.text.lower()

    metrics_json = client.get("/v1/metrics/models?window_hours=24").json()
    assert metrics_json["total_records"] >= 7
    model_ids = {m["model_id"] for m in metrics_json["by_model"]}
    assert "qwen-image" in model_ids
    assert "wan22" in model_ids

    prom = client.get("/v1/metrics/prometheus")
    assert prom.status_code == 200
    assert "text/plain" in prom.headers["content-type"]
    assert "# TYPE vf_gpus_total gauge" in prom.text
    assert "vf_queue_depth{" in prom.text
    assert "vf_model_infer_sec_avg{" in prom.text

    # Verify monitor.py terminal snapshot, CSV export & alert check
    snap = monitor_cli.render_snapshot(sys_status, proj_status, metrics_json)
    assert "Video Factory" in snap
    csv_path = tmp_path / "perf.csv"
    monitor_cli.export_model_metrics_csv(metrics_json, str(csv_path))
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == len(metrics_json["by_model"])
    assert monitor_cli.evaluate_alerts(sys_status, min_disk_free_gb=0.1, max_queue_depth=100, max_offline_gpus=0) == []
