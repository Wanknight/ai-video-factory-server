"""Step-1 stop-bleeding: Wan2.2 draft mode must not run without the Lightning LoRA (K17)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gateway.config import load_settings  # noqa: E402
from workers.worker_video_wan22 import Wan22Worker  # noqa: E402


def _wan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, lora: str | None, dry_run: bool) -> Wan22Worker:
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    if lora is None:
        monkeypatch.delenv("VF_WAN22_LORA_PATH", raising=False)
    else:
        monkeypatch.setenv("VF_WAN22_LORA_PATH", lora)
    return Wan22Worker(gpu_id=0, settings=load_settings(), dry_run=dry_run)


def _input_png(tmp_path: Path) -> Path:
    p = tmp_path / "front.png"
    Image.new("RGB", (512, 512), (40, 80, 120)).save(p, format="PNG")
    return p


VALID = {"mode": "draft", "width": 512, "height": 512, "fps": 16, "duration_sec": 4.0, "num_frames": 65}


def test_draft_without_lora_fails_in_real_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _wan(tmp_path, monkeypatch, lora=None, dry_run=False)

    with pytest.raises(ValueError, match="VF_WAN22_LORA_PATH"):
        worker.validate_params(prompt="x", params=dict(VALID), input_paths=[_input_png(tmp_path)])


def test_draft_with_nonexistent_lora_path_fails_in_real_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _wan(tmp_path, monkeypatch, lora=str(tmp_path / "missing_lora"), dry_run=False)

    with pytest.raises(ValueError, match="VF_WAN22_LORA_PATH"):
        worker.validate_params(prompt="x", params=dict(VALID), input_paths=[_input_png(tmp_path)])


def test_draft_with_existing_lora_path_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lora_dir = tmp_path / "lightning_lora"
    lora_dir.mkdir()
    worker = _wan(tmp_path, monkeypatch, lora=str(lora_dir), dry_run=False)

    out = worker.validate_params(prompt="x", params=dict(VALID), input_paths=[_input_png(tmp_path)])

    assert out["mode"] == "draft"
    assert out["steps"] == 4


def test_final_mode_does_not_need_lora(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard: only draft mode depends on the LoRA."""
    worker = _wan(tmp_path, monkeypatch, lora=None, dry_run=False)

    out = worker.validate_params(prompt="x", params={**VALID, "mode": "final"}, input_paths=[_input_png(tmp_path)])

    assert out["mode"] == "final"
    assert out["steps"] == 24


def test_draft_without_lora_is_still_allowed_in_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard: dry-run validates the pipeline on non-GPU hosts without a LoRA directory."""
    worker = _wan(tmp_path, monkeypatch, lora=None, dry_run=True)

    out = worker.validate_params(prompt="x", params=dict(VALID), input_paths=[])

    assert out["mode"] == "draft"
