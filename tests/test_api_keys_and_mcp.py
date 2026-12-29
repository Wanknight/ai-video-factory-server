"""End-to-end tests for Redis dynamic API keys and remote Streamable HTTP /mcp endpoint."""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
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
from tests.mock_worker import MockWorkerPool


def _make_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_env: dict | None = None):
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    monkeypatch.setenv("VF_POOL_PROFILE", "prod")
    monkeypatch.delenv("VF_API_TOKEN", raising=False)
    monkeypatch.delenv("VF_API_TOKENS", raising=False)
    monkeypatch.delenv("VF_TRUSTED_PROXIES", raising=False)
    monkeypatch.delenv("VF_PUBLIC_BASE_URL", raising=False)
    monkeypatch.setenv("VF_API_TOKEN", "admin_boot_token")
    for k, v in (extra_env or {}).items():
        monkeypatch.setenv(k, v)

    settings = load_settings()
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(settings=settings, redis_client=fake_r, enable_reaper=False)
    client = TestClient(app)
    workers = MockWorkerPool(app.state.scheduler, app.state.storage, tmp_path / "mock_media")
    workers.register_all_heartbeats()
    return app, client, workers


def _start_drainer(workers: MockWorkerPool, stop_event: threading.Event) -> threading.Thread:
    def _loop():
        while not stop_event.is_set():
            workers.drain_all()
            time.sleep(0.02)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def _sample_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 180, 90)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_dynamic_api_keys_lifecycle_scopes_models_and_rpm(tmp_path, monkeypatch):
    _, client, _ = _make_env(tmp_path, monkeypatch)
    admin_h = {"Authorization": "Bearer admin_boot_token"}

    # Unauthenticated cannot manage keys
    assert client.get("/v1/admin/keys").status_code == 401

    # Create a scoped, model-restricted, RPM-limited client key
    cr = client.post(
        "/v1/admin/keys",
        headers=admin_h,
        json={
            "user": "alice",
            "name": "alice-192-image-only",
            "role": "user",
            "scopes": ["models:read", "images:write"],
            "allowed_projects": ["proj_alice"],
            "allowed_models": ["qwen-image"],
            "rpm_limit": 5,
            "ttl_sec": 3600,
        },
    )
    assert cr.status_code == 201, cr.text
    created = cr.json()
    raw_key = created["api_key"]
    key_id = created["key"]["key_id"]
    assert raw_key.startswith("vf_")
    assert "key_hash" not in created["key"]

    # List endpoint never exposes raw key or hash
    lst = client.get("/v1/admin/keys", headers=admin_h)
    assert lst.status_code == 200
    assert len(lst.json()["data"]) == 1
    assert "key_hash" not in lst.json()["data"][0]
    assert "api_key" not in lst.json()["data"][0]

    alice_h = {"Authorization": f"Bearer {raw_key}"}

    # Non-admin key cannot access /v1/admin/keys
    assert client.get("/v1/admin/keys", headers=alice_h).status_code == 403

    # /v1/models filtered to allowed_models only
    models_r = client.get("/v1/models", headers=alice_h)
    assert models_r.status_code == 200
    assert [m["id"] for m in models_r.json()["data"]] == ["qwen-image"]

    # Missing scope -> 403
    no_vid = client.post("/v1/videos", headers=alice_h, json={"model": "wan22", "prompt": "blocked", "seconds": 1})
    assert no_vid.status_code == 403
    assert no_vid.json()["error"]["code"] == "insufficient_scope"

    # Missing mcp:use scope -> 403
    no_mcp = client.post("/mcp", headers=alice_h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert no_mcp.status_code == 403

    # Disallowed model -> 403 model_not_allowed
    bad_mod = client.post(
        "/v1/images/generations",
        headers=alice_h,
        json={"model": "qwen-image-edit", "prompt": "nope"},
    )
    assert bad_mod.status_code == 403
    assert bad_mod.json()["error"]["code"] == "model_not_allowed"

    # 6th request in the same minute hits RPM limit (5) -> 429
    rl = client.get("/v1/models", headers=alice_h)
    assert rl.status_code == 429
    assert int(rl.headers.get("retry-after", "0")) >= 1

    # Revoke immediately -> 401 without restart
    rev = client.post(f"/v1/admin/keys/{key_id}/revoke", headers=admin_h)
    assert rev.status_code == 200
    assert rev.json()["revoked"] is True
    assert client.get("/v1/models", headers=alice_h).status_code == 401

    # Delete key record
    dr = client.delete(f"/v1/admin/keys/{key_id}", headers=admin_h)
    assert dr.status_code == 200
    assert dr.json()["deleted"] is True
    assert client.get(f"/v1/admin/keys/{key_id}", headers=admin_h).status_code == 404


def test_remote_mcp_http_e2e_through_forwarded_proxy(tmp_path, monkeypatch):
    _, client, workers = _make_env(
        tmp_path,
        monkeypatch,
        extra_env={"VF_TRUSTED_PROXIES": "*"},
    )
    admin_h = {"Authorization": "Bearer admin_boot_token"}
    cr = client.post(
        "/v1/admin/keys",
        headers=admin_h,
        json={
            "user": "bob",
            "name": "bob-remote-mcp",
            "allowed_projects": ["proj_bob"],
            "rpm_limit": 0,
        },
    )
    assert cr.status_code == 201
    bob_key = cr.json()["api_key"]
    mcp_h = {
        "Authorization": f"Bearer {bob_key}",
        "X-Forwarded-Proto": "https",
        "X-Forwarded-Host": "vf-relay.internal:8443",
    }

    # 1. initialize
    init_r = client.post("/mcp", headers=mcp_h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_r.status_code == 200
    assert init_r.headers.get("mcp-session-id")
    assert init_r.json()["result"]["serverInfo"]["name"] == "videoflow-gateway"
    mcp_h["Mcp-Session-Id"] = init_r.headers["mcp-session-id"]

    # 2. notifications/initialized -> 202
    notif = client.post("/mcp", headers=mcp_h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif.status_code == 202

    # 3. tools/list
    tl = client.post("/mcp", headers=mcp_h, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tl.status_code == 200
    tool_names = {t["name"] for t in tl.json()["result"]["tools"]}
    assert {
        "list_models",
        "generate_image",
        "edit_image",
        "generate_speech",
        "create_video",
        "get_video_status",
        "list_videos",
        "cancel_video",
    }.issubset(tool_names)

    stop = threading.Event()
    drainer = _start_drainer(workers, stop)
    try:
        # 4. generate_image returns signed URL preserving https://vf-relay.internal:8443
        gen_r = client.post(
            "/mcp",
            headers=mcp_h,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "generate_image", "arguments": {"prompt": "modern office lobby", "size": "512x512"}},
            },
        )
        assert gen_r.status_code == 200
        res_obj = gen_r.json()["result"]
        assert res_obj["isError"] is False
        payload = json.loads(res_obj["content"][0]["text"])
        url = payload["images"][0]["url"]
        assert url.startswith("https://vf-relay.internal:8443/v1/assets/")
        assert "sig=" in url

        # 5. edit_image
        edit_r = client.post(
            "/mcp",
            headers=mcp_h,
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "edit_image",
                    "arguments": {"prompt": "warm sunset light", "image_base64": _sample_png_b64()},
                },
            },
        )
        assert edit_r.json()["result"]["isError"] is False

        # 6. generate_speech
        tts_r = client.post(
            "/mcp",
            headers=mcp_h,
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "generate_speech", "arguments": {"input": "欢迎使用视频工厂。"}},
            },
        )
        assert tts_r.json()["result"]["isError"] is False
        tts_payload = json.loads(tts_r.json()["result"]["content"][0]["text"])
        assert tts_payload["url"].startswith("https://vf-relay.internal:8443/v1/assets/")

        # 7. create_video -> list_videos -> get_video_status
        vid_r = client.post(
            "/mcp",
            headers=mcp_h,
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "create_video", "arguments": {"prompt": "slow push in", "seconds": 1}},
            },
        )
        vid_payload = json.loads(vid_r.json()["result"]["content"][0]["text"])
        vid_id = vid_payload["id"]

        lst_r = client.post(
            "/mcp",
            headers=mcp_h,
            json={"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "list_videos", "arguments": {}}},
        )
        lst_payload = json.loads(lst_r.json()["result"]["content"][0]["text"])
        assert any(v["id"] == vid_id for v in lst_payload["videos"])

        # Poll completed
        done = False
        for _ in range(100):
            st_r = client.post(
                "/mcp",
                headers=mcp_h,
                json={
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "get_video_status", "arguments": {"video_id": vid_id}},
                },
            )
            st_payload = json.loads(st_r.json()["result"]["content"][0]["text"])
            if st_payload["status"] == "completed":
                assert st_payload["video_url"].startswith("https://vf-relay.internal:8443/v1/assets/")
                done = True
                break
            time.sleep(0.02)
        assert done
    finally:
        stop.set()
        drainer.join(timeout=2)
