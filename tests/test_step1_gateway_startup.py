"""Step-1 stop-bleeding: the gateway must not serve as anonymous admin on a non-loopback address (K20).

The guard runs in the app's lifespan, i.e. when the gateway is actually served. Importing
``gateway.main`` (tests, linters, type checkers) and building the app with explicit settings
never trip it.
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

from gateway.config import check_insecure_startup, load_settings  # noqa: E402
from gateway.main import create_app  # noqa: E402


def _settings_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, host: str, tokens_env: dict[str, str]):
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    monkeypatch.setenv("VF_HOST", host)
    monkeypatch.delenv("VF_ALLOW_INSECURE", raising=False)
    for k in ("VF_API_TOKEN", "VF_API_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in tokens_env.items():
        monkeypatch.setenv(k, v)
    return load_settings()


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "example.internal"])
def test_no_token_on_non_loopback_bind_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    settings = _settings_with(tmp_path, monkeypatch, host=host, tokens_env={})

    reason = check_insecure_startup(settings)

    assert reason is not None
    assert "VF_API_TOKEN" in reason
    assert "VF_ALLOW_INSECURE" in reason


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_no_token_on_loopback_bind_is_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    settings = _settings_with(tmp_path, monkeypatch, host=host, tokens_env={})

    assert check_insecure_startup(settings) is None


def test_with_token_on_non_loopback_bind_is_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_with(tmp_path, monkeypatch, host="0.0.0.0", tokens_env={"VF_API_TOKEN": "s3cret-token-value"})

    assert check_insecure_startup(settings) is None


def test_with_multi_token_config_on_non_loopback_bind_is_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_with(
        tmp_path,
        monkeypatch,
        host="0.0.0.0",
        tokens_env={"VF_API_TOKENS": '{"tok-alice": {"user": "alice", "role": "user", "allowed_projects": ["proj_a"]}}'},
    )

    assert settings.auth_enabled is True
    assert check_insecure_startup(settings) is None


def test_explicit_insecure_opt_in_is_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_with(tmp_path, monkeypatch, host="0.0.0.0", tokens_env={})
    monkeypatch.setenv("VF_ALLOW_INSECURE", "1")

    assert check_insecure_startup(settings) is None


def test_insecure_opt_in_must_be_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a clear "1"/"true"/"yes" counts; "0", empty or garbage must not unlock it."""
    settings = _settings_with(tmp_path, monkeypatch, host="0.0.0.0", tokens_env={})

    for value in ("", "0", "false", "no", "off", "maybe"):
        monkeypatch.setenv("VF_ALLOW_INSECURE", value)
        assert check_insecure_startup(settings) is not None, f"{value!r} must not opt in"


def test_gateway_module_refuses_to_start_insecurely(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard must sit on the real startup path (module import), not only in a helper."""
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    monkeypatch.setenv("VF_HOST", "0.0.0.0")
    for k in ("VF_API_TOKEN", "VF_API_TOKENS", "VF_ALLOW_INSECURE"):
        monkeypatch.delenv(k, raising=False)
    settings = load_settings()

    app = create_app(settings=settings, redis_client=fakeredis.FakeRedis(decode_responses=True), enable_reaper=False)

    # Importing the module must stay side-effect free with respect to the guard: tests,
    # linters and type checkers import gateway.main for create_app().
    import gateway.main as gw

    assert callable(gw.create_app)

    # Serving the app is what runs the lifespan, and that is where the guard lives.
    with pytest.raises(Exception) as excinfo, TestClient(app):
        pass

    assert "Refusing to start" in str(excinfo.value)
    assert "VF_API_TOKEN" in str(excinfo.value)


def test_gateway_starts_when_insecure_is_acknowledged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The opt-in must actually work, or the guard would be a brick wall."""
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    monkeypatch.setenv("VF_HOST", "0.0.0.0")
    monkeypatch.setenv("VF_ALLOW_INSECURE", "1")
    for k in ("VF_API_TOKEN", "VF_API_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    settings = load_settings()

    app = create_app(settings=settings, redis_client=fakeredis.FakeRedis(decode_responses=True), enable_reaper=False)

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200


def test_gateway_serves_normally_with_a_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    monkeypatch.setenv("VF_HOST", "0.0.0.0")
    monkeypatch.setenv("VF_API_TOKEN", "tok-for-this-test")
    monkeypatch.delenv("VF_ALLOW_INSECURE", raising=False)
    settings = load_settings()

    app = create_app(settings=settings, redis_client=fakeredis.FakeRedis(decode_responses=True), enable_reaper=False)

    with TestClient(app) as client:
        assert client.get("/v1/system/status").status_code == 401
        assert client.get("/v1/system/status", headers={"Authorization": "Bearer tok-for-this-test"}).status_code == 200
