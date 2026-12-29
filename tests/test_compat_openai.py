"""Tests for the OpenAI-compatible adapter layer (New API integration)."""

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
    monkeypatch.delenv("VF_WAN22_LORA_PATH", raising=False)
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
    assert {"qwen-image", "qwen-image-edit", "qwen3-tts-asr", "qwen3-tts", "tts-1", "wan22"}.issubset(ids)
    # In prod profile, cardless arena models must not be advertised.
    assert "ltx25" not in ids
    assert "h3" not in ids


def test_openai_images_speech_edits_and_videos_e2e(tmp_path, monkeypatch):
    tokens = {
        "tok_newapi": {"user": "newapi", "role": "user", "allowed_projects": ["proj_newapi"]},
    }
    _, client, workers = _make_env(
        tmp_path,
        monkeypatch,
        extra_env={"VF_API_TOKENS": json.dumps(tokens)},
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
        data = img_r.json()["data"]
        assert len(data) == 2
        raw_png = base64.b64decode(data[0]["b64_json"])
        assert Image.open(io.BytesIO(raw_png)).size[0] > 0

        # 2. POST /v1/images/generations (url)
        img_url_r = client.post(
            "/v1/images/generations",
            headers=headers,
            json={"model": "qwen-image", "prompt": "clean slate wall", "response_format": "url"},
        )
        assert img_url_r.status_code == 200
        assert img_url_r.json()["data"][0]["url"].startswith("/v1/assets/")

        # 3. POST /v1/images/edits
        edit_r = client.post(
            "/v1/images/edits",
            headers=headers,
            files={"image": ("front.png", _sample_png(), "image/png")},
            data={"prompt": "soft key light from top-left", "model": "qwen-image-edit", "response_format": "b64_json"},
        )
        assert edit_r.status_code == 200, edit_r.text
        assert base64.b64decode(edit_r.json()["data"][0]["b64_json"]).startswith(b"\x89PNG")

        # 4. POST /v1/audio/speech (using OpenAI alias `tts-1`)
        tts_r = client.post(
            "/v1/audio/speech",
            headers=headers,
            json={"model": "tts-1", "input": "三秒极速开锁，重新定义入户安全。", "voice": "vivian"},
        )
        assert tts_r.status_code == 200, tts_r.text
        assert "audio/wav" in tts_r.headers["content-type"]
        assert tts_r.content[:4] == b"RIFF"

        # 5. POST /v1/videos -> GET /v1/videos/{id} -> GET /v1/videos/{id}/content
        b64_in = base64.b64encode(_sample_png()).decode("ascii")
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
    assert "no card" in r.json()["detail"].lower()
