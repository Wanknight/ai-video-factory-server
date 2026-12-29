"""Tests for the OpenAI-compatible adapter layer (New API & dual-LAN proxy integration)."""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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
    monkeypatch.delenv("VF_WAN22_LORA_PATH", raising=False)
    monkeypatch.delenv("VF_TRUSTED_PROXIES", raising=False)
    monkeypatch.delenv("VF_PUBLIC_BASE_URL", raising=False)
    monkeypatch.delenv("VF_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("VF_ASSET_SIGNING_SECRET", raising=False)
    for k, v in (extra_env or {}).items():
        monkeypatch.setenv(k, v)

    settings = load_settings()
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(settings=settings, redis_client=fake_r, enable_reaper=False)
    client = TestClient(app)
    workers = MockWorkerPool(app.state.scheduler, app.state.storage, tmp_path / "mock_media")
    workers.register_all_heartbeats()
    return app, client, workers


def _start_background_drainer(workers: MockWorkerPool, stop_event: threading.Event) -> threading.Thread:
    def _loop():
        while not stop_event.is_set():
            workers.drain_all()
            time.sleep(0.02)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def _sample_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 120, 220)).save(buf, format="PNG")
    return buf.getvalue()


def test_openai_models_respects_active_profile(tmp_path, monkeypatch):
    _, client, _ = _make_env(tmp_path, monkeypatch)
    r = client.get("/v1/models")
    assert r.status_code == 200
    ids = {m["id"] for m in r.json()["data"]}
    assert {"qwen-image", "qwen-image-edit", "qwen3-tts-asr", "qwen3-tts", "tts-1", "tts-1-hd", "wan22"}.issubset(ids)
    # In prod profile, cardless arena models must not be advertised.
    assert "ltx25" not in ids
    assert "h3" not in ids

    # Single model lookup & alias lookup
    m = client.get("/v1/models/tts-1")
    assert m.status_code == 200
    assert m.json()["id"] == "tts-1"

    m404 = client.get("/v1/models/ltx25")
    assert m404.status_code == 404
    assert m404.json()["error"]["code"] == "model_not_found"


def test_openai_images_speech_edits_and_videos_e2e(tmp_path, monkeypatch):
    tokens = {
        "tok_newapi": {"user": "newapi", "role": "user", "allowed_projects": ["proj_newapi"]},
    }
    _, client, workers = _make_env(
        tmp_path,
        monkeypatch,
        extra_env={
            "VF_API_TOKENS": json.dumps(tokens),
            "VF_ASSET_SIGNING_SECRET": "test-signing-secret-123",
        },
    )
    headers = {"Authorization": "Bearer tok_newapi"}

    # Missing token must fail 401
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=headers).status_code == 200

    stop = threading.Event()
    drainer = _start_background_drainer(workers, stop)
    try:
        # 1. POST /v1/images/generations (b64_json)
        img_r = client.post(
            "/v1/images/generations",
            headers=headers,
            json={"model": "qwen-image", "prompt": "minimalist studio backdrop", "size": "512x512", "n": 2},
        )
        assert img_r.status_code == 200, img_r.text
        assert img_r.headers.get("x-vf-task-id")
        data = img_r.json()["data"]
        assert len(data) == 2
        raw_png = base64.b64decode(data[0]["b64_json"])
        assert Image.open(io.BytesIO(raw_png)).size[0] > 0

        # 2. POST /v1/images/generations (url) -> signed URL works WITHOUT Bearer header
        img_url_r = client.post(
            "/v1/images/generations",
            headers=headers,
            json={"model": "qwen-image", "prompt": "clean slate wall", "response_format": "url"},
        )
        assert img_url_r.status_code == 200
        signed_img_url = img_url_r.json()["data"][0]["url"]
        assert signed_img_url.startswith("/v1/assets/")
        assert "exp=" in signed_img_url and "sig=" in signed_img_url

        # Download signed URL without Authorization header
        dl = client.get(signed_img_url)
        assert dl.status_code == 200
        assert dl.content.startswith(b"\x89PNG")

        # Tampered signature must fail 401; unsigned URL without token must fail 401
        parsed = urlparse(signed_img_url)
        qs = parse_qs(parsed.query)
        bad_sig_url = f"{parsed.path}?exp={qs['exp'][0]}&sig=deadbeef"
        assert client.get(bad_sig_url).status_code == 401
        assert client.get(parsed.path).status_code == 401

        # 3. POST /v1/images/edits (multipart)
        edit_r = client.post(
            "/v1/images/edits",
            headers=headers,
            files={"image": ("front.png", _sample_png(), "image/png")},
            data={"prompt": "soft key light from top-left", "model": "qwen-image-edit", "response_format": "b64_json"},
        )
        assert edit_r.status_code == 200, edit_r.text
        assert base64.b64decode(edit_r.json()["data"][0]["b64_json"]).startswith(b"\x89PNG")

        # 3b. POST /v1/images/edits (JSON with base64 and n=2)
        b64_in = base64.b64encode(_sample_png()).decode("ascii")
        edit_json_r = client.post(
            "/v1/images/edits",
            headers=headers,
            json={
                "model": "qwen-image-edit",
                "prompt": "clean marble countertop",
                "image_base64": f"data:image/png;base64,{b64_in}",
                "n": 2,
                "response_format": "url",
            },
        )
        assert edit_json_r.status_code == 200, edit_json_r.text
        assert len(edit_json_r.json()["data"]) == 2
        assert "sig=" in edit_json_r.json()["data"][0]["url"]

        # 4. POST /v1/audio/speech (using OpenAI alias `tts-1`)
        tts_r = client.post(
            "/v1/audio/speech",
            headers=headers,
            json={"model": "tts-1", "input": "三秒极速开锁，重新定义入户安全。", "voice": "vivian"},
        )
        assert tts_r.status_code == 200, tts_r.text
        assert "audio/wav" in tts_r.headers["content-type"]
        assert tts_r.content[:4] == b"RIFF"
        assert tts_r.headers.get("x-vf-task-id")

        bad_fmt = client.post(
            "/v1/audio/speech",
            headers=headers,
            json={"model": "tts-1", "input": "hello", "response_format": "ogg"},
        )
        assert bad_fmt.status_code == 400
        assert bad_fmt.json()["error"]["code"] == "unsupported_format"

        # 5. POST /v1/videos (JSON) -> GET /v1/videos -> GET /v1/videos/{id} -> /content
        vid_sub = client.post(
            "/v1/videos",
            headers=headers,
            json={"model": "wan22", "prompt": "slow dolly in", "seconds": 1, "size": "480x832", "image_base64": b64_in},
        )
        assert vid_sub.status_code == 200, vid_sub.text
        vid_id = vid_sub.json()["id"]

        # Poll until completed
        final_status = None
        for _ in range(100):
            st = client.get(f"/v1/videos/{vid_id}", headers=headers)
            assert st.status_code == 200
            final_status = st.json()
            if final_status["status"] == "completed":
                break
            time.sleep(0.02)
        assert final_status is not None and final_status["status"] == "completed"
        assert final_status["video_url"].startswith("/v1/assets/")
        assert "sig=" in final_status["video_url"]

        # Download signed video_url without auth header
        assert client.get(final_status["video_url"]).status_code == 200

        # Cannot cancel an already completed video
        del_done = client.delete(f"/v1/videos/{vid_id}", headers=headers)
        assert del_done.status_code == 409
        assert del_done.json()["error"]["code"] == "video_not_cancelable"

        # Multipart video creation
        vid_mp = client.post(
            "/v1/videos",
            headers=headers,
            files={"input_reference": ("ref.png", _sample_png(), "image/png")},
            data={"model": "wan22", "prompt": "gentle pan right", "seconds": "1", "size": "480x832"},
        )
        assert vid_mp.status_code == 200, vid_mp.text

        # GET /v1/videos lists caller's videos
        lst = client.get("/v1/videos", headers=headers)
        assert lst.status_code == 200
        ids = {v["id"] for v in lst.json()["data"]}
        assert vid_id in ids and vid_mp.json()["id"] in ids

        content_r = client.get(f"/v1/videos/{vid_id}/content", headers=headers)
        assert content_r.status_code == 200
        assert content_r.headers["content-type"] == "video/mp4"
        assert len(content_r.content) > 100

        # HTTP Range on /v1/videos/{id}/content
        range_r = client.get(f"/v1/videos/{vid_id}/content", headers={**headers, "Range": "bytes=0-15"})
        assert range_r.status_code == 206
        assert len(range_r.content) == 16
    finally:
        stop.set()
        drainer.join(timeout=2)


def test_openai_videos_refuses_cardless_model_in_prod(tmp_path, monkeypatch):
    _, client, _ = _make_env(tmp_path, monkeypatch)
    r = client.post("/v1/videos", json={"model": "ltx25", "prompt": "test", "seconds": 1})
    assert r.status_code == 400
    assert "no card" in r.json()["error"]["message"].lower()


def test_openai_video_cancel_and_tenant_fairness(tmp_path, monkeypatch):
    tokens = {
        "tok_newapi": {"user": "newapi", "role": "user", "allowed_projects": ["proj_newapi"]},
        "tok_other": {"user": "other", "role": "user", "allowed_projects": ["proj_other"]},
    }
    app, client, _ = _make_env(
        tmp_path,
        monkeypatch,
        extra_env={"VF_API_TOKENS": json.dumps(tokens)},
    )
    h_alice = {"Authorization": "Bearer tok_newapi", "X-VF-Tenant": "alice"}
    h_bob = {"Authorization": "Bearer tok_newapi", "X-VF-Tenant": "bob"}
    h_other = {"Authorization": "Bearer tok_other"}

    r_alice = client.post("/v1/videos", headers=h_alice, json={"model": "wan22", "prompt": "alice clip", "seconds": 1})
    r_bob = client.post("/v1/videos", headers=h_bob, json={"model": "wan22", "prompt": "bob clip", "seconds": 1})
    assert r_alice.status_code == 200 and r_bob.status_code == 200

    t_alice = app.state.scheduler.get_task(r_alice.json()["id"])
    t_bob = app.state.scheduler.get_task(r_bob.json()["id"])
    assert t_alice["project_id"] == "proj_newapi__alice"
    assert t_bob["project_id"] == "proj_newapi__bob"

    # Cross-tenant user cannot read or cancel another token's video
    assert client.get(f"/v1/videos/{t_alice['task_id']}", headers=h_other).status_code == 403
    assert client.delete(f"/v1/videos/{t_alice['task_id']}", headers=h_other).status_code == 403

    # Cancel queued video via DELETE /v1/videos/{id}
    del_r = client.delete(f"/v1/videos/{t_alice['task_id']}", headers=h_alice)
    assert del_r.status_code == 200
    assert del_r.json() == {
        "id": t_alice["task_id"],
        "object": "video.deleted",
        "deleted": True,
        "status": "canceled",
    }

    # Explicit unrelated project header is blocked
    bad_proj = client.post(
        "/v1/videos",
        headers={"Authorization": "Bearer tok_newapi", "X-VF-Project-Id": "proj_other"},
        json={"model": "wan22", "prompt": "forbidden", "seconds": 1},
    )
    assert bad_proj.status_code == 403


def test_openai_forwarded_origin_cors_and_external_openapi(tmp_path, monkeypatch):
    tokens = {
        "tok_newapi": {"user": "newapi", "role": "user", "allowed_projects": ["proj_newapi"]},
    }
    _, client, workers = _make_env(
        tmp_path,
        monkeypatch,
        extra_env={
            "VF_API_TOKENS": json.dumps(tokens),
            "VF_TRUSTED_PROXIES": "*",
            "VF_CORS_ORIGINS": "http://192.168.1.50:3000,https://vf.internal:8443",
        },
    )
    headers = {
        "Authorization": "Bearer tok_newapi",
        "X-Forwarded-Proto": "https",
        "X-Forwarded-Host": "vf-relay.internal:8443",
    }

    # CORS preflight allows configured origin
    preflight = client.options(
        "/v1/images/generations",
        headers={
            "Origin": "http://192.168.1.50:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization,Content-Type,X-VF-Tenant",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://192.168.1.50:3000"

    # Filtered external OpenAPI excludes internal/ops routes
    oa = client.get("/openapi-external.json")
    assert oa.status_code == 200
    paths = set(oa.json()["paths"].keys())
    assert "/v1/images/generations" in paths
    assert "/v1/videos/{video_id}" in paths
    assert "/v1/batches/submit" not in paths
    assert "/v1/metrics/prometheus" not in paths

    # Forwarded origin is preserved (including :8443 port) in signed URLs
    stop = threading.Event()
    drainer = _start_background_drainer(workers, stop)
    try:
        r = client.post(
            "/v1/images/generations",
            headers=headers,
            json={"model": "qwen-image", "prompt": "proxy test", "response_format": "url"},
        )
        assert r.status_code == 200
        url = r.json()["data"][0]["url"]
        assert url.startswith("https://vf-relay.internal:8443/v1/assets/")
        assert "sig=" in url
    finally:
        stop.set()
        drainer.join(timeout=2)
