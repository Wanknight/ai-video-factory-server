"""Step-1 stop-bleeding: launch scripts forward model env vars; shipped default profile is `prod`.

Also: under the shipped `prod` profile the LTX-2.5 and H3 pools have no card. A task routed to
a pool with no card used to be accepted and then sit in the queue forever with nothing to
consume it (which is what makes `vf sweep --models wan22,ltx25,h3` poll endlessly). It must be
refused at submit time instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gateway.config import load_settings  # noqa: E402
from gateway.main import create_app  # noqa: E402

MODEL_ENV_VARS = ("VF_WAN22_LORA_PATH", "VF_H3_EXEC_MODE", "VF_BIREFNET_DIR")


def _forwarded_env_names(script: Path) -> set[str]:
    """Names passed through `exec -e NAME=...` (the host stage of start_bare.sh)."""
    names: set[str] = set()
    for line in script.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith('-e "'):
            names.add(s[len('-e "') :].split("=", 1)[0])
    return names


def test_start_bare_forwards_model_env_vars() -> None:
    names = _forwarded_env_names(SERVER_DIR / "start_bare.sh")

    for required in MODEL_ENV_VARS:
        assert required in names, f"start_bare.sh must forward {required} into the runtime container"


def test_start_all_forwards_model_env_vars() -> None:
    """The containerised path must honour the same variables as the bare-run path."""
    text = (SERVER_DIR / "start_all.sh").read_text(encoding="utf-8")
    forwarded = {name for name in MODEL_ENV_VARS if name in text}

    assert forwarded == set(MODEL_ENV_VARS), f"start_all.sh is missing {set(MODEL_ENV_VARS) - forwarded}"


def test_shipped_default_profile_is_prod(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    monkeypatch.delenv("VF_POOL_PROFILE", raising=False)

    settings = load_settings()

    assert settings.active_profile == "prod"
    pools = [c.pool for c in settings.cards]
    assert len(settings.cards) == 16
    assert pools.count("video_wan22") == 12
    assert "video_h3" not in pools and "video_ltx25" not in pools


def test_arena_profile_is_still_available(tmp_path, monkeypatch) -> None:
    """Regression guard: switching the default must not remove the arena layout."""
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    monkeypatch.setenv("VF_POOL_PROFILE", "arena")

    settings = load_settings()

    pools = [c.pool for c in settings.cards]
    assert len(settings.cards) == 16
    assert pools.count("video_wan22") == 10
    assert pools.count("video_ltx25") == 1 and pools.count("video_h3") == 1


def test_readme_documents_the_insecure_opt_in_and_the_profile() -> None:
    """The two behaviour changes must be explained where the operator reads them."""
    readme = (SERVER_DIR / "README.md").read_text(encoding="utf-8")

    assert "VF_ALLOW_INSECURE" in readme
    assert "VF_API_TOKEN" in readme
    assert "VF_POOL_PROFILE" in readme


# ---------------------------------------------------------------------------
# a pool with no card in the active profile must refuse tasks at submit time
# ---------------------------------------------------------------------------


def _client(tmp_path, monkeypatch, *, profile: str) -> TestClient:
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    monkeypatch.setenv("VF_POOL_PROFILE", profile)
    monkeypatch.setenv("VF_HOST", "127.0.0.1")
    for k in ("VF_API_TOKEN", "VF_API_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    settings = load_settings()
    app = create_app(settings=settings, redis_client=fakeredis.FakeRedis(decode_responses=True), enable_reaper=False)
    return TestClient(app)


@pytest.mark.parametrize("model_id", ["ltx25", "h3"])
def test_task_for_a_pool_without_cards_is_refused_under_prod(tmp_path, monkeypatch, model_id: str) -> None:
    client = _client(tmp_path, monkeypatch, profile="prod")

    resp = client.post(
        "/v1/batches/submit",
        json={"project_id": "p", "tasks": [{"task_type": "i2v", "model_id": model_id, "prompt": "x"}]},
    )

    assert resp.status_code == 400, "a task nobody can ever pick up must not be queued"
    assert model_id in resp.json()["detail"]
    assert "VF_POOL_PROFILE" in resp.json()["detail"] or "arena" in resp.json()["detail"]


def test_refused_batch_leaves_nothing_in_the_queue(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch, profile="prod")
    app = client.app

    client.post(
        "/v1/batches/submit",
        json={"project_id": "p", "tasks": [{"task_type": "i2v", "model_id": "ltx25", "prompt": "x"}]},
    )

    assert app.state.scheduler.get_queue_depths()["video_ltx25"]["total_queued"] == 0
    assert app.state.scheduler.dequeue_task("video_ltx25", 10) is None


def test_same_task_is_accepted_under_arena(tmp_path, monkeypatch) -> None:
    """Regression guard: refusing must depend on the active layout, not on the model."""
    client = _client(tmp_path, monkeypatch, profile="arena")

    resp = client.post(
        "/v1/batches/submit",
        json={"project_id": "p", "tasks": [{"task_type": "i2v", "model_id": "ltx25", "prompt": "x"}]},
    )

    assert resp.status_code == 200
    assert resp.json()["queued_count"] == 1


def test_pool_with_cards_is_unaffected_under_prod(tmp_path, monkeypatch) -> None:
    """Regression guard: the default profile still accepts everything it has a card for."""
    client = _client(tmp_path, monkeypatch, profile="prod")

    resp = client.post(
        "/v1/batches/submit",
        json={
            "project_id": "p",
            "tasks": [
                {"task_type": "i2v", "model_id": "wan22", "prompt": "x"},
                {"task_type": "gen_image", "prompt": "x"},
                {"task_type": "gen_audio", "prompt": "x"},
                {"task_type": "edit_image", "prompt": "x"},
            ],
        },
    )

    assert resp.status_code == 200
    assert resp.json()["queued_count"] == 4


def _queued_total(app) -> int:
    return sum(d["total_queued"] for d in app.state.scheduler.get_queue_depths().values())


def test_sweep_naming_a_cardless_model_is_refused_whole(tmp_path, monkeypatch) -> None:
    """A cross-model sweep must fail up front and leave nothing queued, not enqueue the models that do have cards."""
    client = _client(tmp_path, monkeypatch, profile="prod")

    resp = client.post(
        "/v1/experiments/sweep",
        json={
            "project_id": "p",
            "task_type": "i2v",
            "prompt": "x",
            "variants": {"model_id": ["wan22", "ltx25", "h3"], "seed": [1, 2]},
        },
    )

    assert resp.status_code == 400
    assert "ltx25" in resp.json()["detail"]
    assert _queued_total(client.app) == 0, "the wan22 variants must not stay queued after the sweep was refused"
    assert not [k for k in client.app.state.redis.keys("batch:*") if not k.endswith(":tasks")]


@pytest.mark.parametrize(
    "tasks",
    [
        # the routable task first, the cardless one second: the shape that used to leave the first queued
        [
            {"task_type": "i2v", "model_id": "wan22", "prompt": "a"},
            {"task_type": "i2v", "model_id": "ltx25", "prompt": "b"},
        ],
        # cardless first, routable second
        [
            {"task_type": "i2v", "model_id": "h3", "prompt": "a"},
            {"task_type": "i2v", "model_id": "wan22", "prompt": "b"},
        ],
        # routable, routable, cardless
        [
            {"task_type": "i2v", "model_id": "wan22", "prompt": "a"},
            {"task_type": "gen_image", "prompt": "b"},
            {"task_type": "i2v", "model_id": "ltx25", "prompt": "c"},
        ],
    ],
)
def test_mixed_batch_with_a_cardless_task_is_refused_as_a_whole(tmp_path, monkeypatch, tasks) -> None:
    """No task of a refused batch may stay queued: the client gets no id for it and cannot cancel it."""
    client = _client(tmp_path, monkeypatch, profile="prod")

    resp = client.post("/v1/batches/submit", json={"project_id": "p", "tasks": tasks})

    assert resp.status_code == 400
    assert _queued_total(client.app) == 0
    assert not [k for k in client.app.state.redis.keys("batch:*") if not k.endswith(":tasks")]
    assert not client.app.state.redis.smembers("projects:active")


def test_valid_mixed_batch_is_still_accepted_as_a_whole(tmp_path, monkeypatch) -> None:
    """Regression guard: pre-validating the whole batch must not break an all-routable batch."""
    client = _client(tmp_path, monkeypatch, profile="prod")

    resp = client.post(
        "/v1/batches/submit",
        json={
            "project_id": "p",
            "tasks": [
                {"task_type": "i2v", "model_id": "wan22", "prompt": "a"},
                {"task_type": "gen_audio", "prompt": "b"},
            ],
        },
    )

    assert resp.status_code == 200
    assert resp.json()["queued_count"] == 2
    assert len(resp.json()["task_ids"]) == 2
