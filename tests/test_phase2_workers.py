"""Phase 2 tests: 6 inference workers, parameter validation, standalone smoke tests & bare-run scripts."""

from __future__ import annotations

import ast
import io
import json
import py_compile
import subprocess
import sys
from pathlib import Path

import fakeredis
import pytest
from PIL import Image

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gateway.config import load_settings
from gateway.schemas import Priority
from workers.worker_audio import AudioWorker
from workers.worker_edit import EditWorker
from workers.worker_t2i import T2IWorker
from workers.worker_video_h3 import MiniMaxH3Worker
from workers.worker_video_ltx25 import LTX25Worker
from workers.worker_video_wan22 import Wan22Worker

ALL_WORKERS = [
    (EditWorker, "worker_edit.py", "png"),
    (T2IWorker, "worker_t2i.py", "png"),
    (Wan22Worker, "worker_video_wan22.py", "mp4"),
    (LTX25Worker, "worker_video_ltx25.py", "mp4"),
    (MiniMaxH3Worker, "worker_video_h3.py", "mp4"),
    (AudioWorker, "worker_audio.py", "wav"),
]


def _make_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VF_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("VF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VF_CONFIG_PATH", str(SERVER_DIR / "config" / "pool_config.yaml"))
    return load_settings()


def _make_input_png(path: Path) -> Path:
    Image.new("RGB", (512, 512), (40, 80, 120)).save(path, format="PNG")
    return path


def test_bare_run_scripts_and_dockerfile_reference():
    full_image = "docker.io/library/asllm:2.2.1-pytorch2.13.0-ubuntu24.04-sail2.2.0-cuda13.0-sglang0.5.22-vllm0.27.0-py312"
    for name in ("start_bare.sh", "stop_bare.sh"):
        path = SERVER_DIR / name
        assert path.exists(), f"Missing {name}"
        raw = path.read_bytes()
        assert b"\r" not in raw, f"{name} must use LF line endings for Linux"
    start_text = (SERVER_DIR / "start_bare.sh").read_text(encoding="utf-8")
    assert full_image in start_text
    assert "CUDA_VISIBLE_DEVICES=" in start_text
    assert "nohup" in start_text
    assert "protected_packages.txt" in start_text
    assert full_image in (SERVER_DIR / "Dockerfile").read_text(encoding="utf-8")


def test_workers_compile_and_no_forbidden_imports():
    forbidden_imports = {"xformers", "sageattention", "ltx_kernels", "flash_attn", "sglang", "vllm"}
    worker_files = list((SERVER_DIR / "workers").glob("*.py"))
    assert len(worker_files) >= 8

    for fp in worker_files:
        py_compile.compile(str(fp), doraise=True)
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports, f"{alias.name} in {fp}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports, f"{node.module} in {fp}"


def test_worker_parameter_validation_rules(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path, monkeypatch)
    img = _make_input_png(tmp_path / "front.png")

    # 1. EditWorker rejects non-commercial RMBG-2.0
    ew = EditWorker(gpu_id=12, settings=settings, dry_run=True)
    ok_edit = ew.validate_params(prompt="relight", params={"width": 512, "height": 512}, input_paths=[img])
    assert ok_edit["cutout_model"] == "ZhengPeng7/BiRefNet"
    with pytest.raises(ValueError, match="non-commercial"):
        ew.validate_params(prompt="relight", params={"cutout_model": "briaai/RMBG-2.0"}, input_paths=[img])

    # 2. T2IWorker rejects empty prompt and non-multiple-of-8 size
    tw = T2IWorker(gpu_id=14, settings=settings, dry_run=True)
    with pytest.raises(ValueError, match="non-empty"):
        tw.validate_params(prompt="   ", params={}, input_paths=[])
    with pytest.raises(ValueError, match="divisible by 8"):
        tw.validate_params(prompt="bg", params={"width": 513, "height": 512}, input_paths=[])

    # 3. Wan2.2 enforces FPS*Seconds+1 & <=5s single-shot & draft/final defaults
    ww = Wan22Worker(gpu_id=0, settings=settings, dry_run=True)
    draft_p = ww.validate_params(prompt="move", params={"mode": "draft", "fps": 16, "duration_sec": 5}, input_paths=[img])
    assert draft_p["num_frames"] == 81
    assert draft_p["steps"] == 4
    assert draft_p["cfg"] == 1.0
    final_p = ww.validate_params(prompt="move", params={"mode": "final", "fps": 16, "duration_sec": 4}, input_paths=[img])
    assert final_p["num_frames"] == 65
    assert final_p["steps"] == 24
    with pytest.raises(ValueError, match="FPS \\* Seconds \\+ 1"):
        ww.validate_params(prompt="move", params={"fps": 16, "duration_sec": 5, "num_frames": 80}, input_paths=[img])
    with pytest.raises(ValueError, match="5.0"):
        ww.validate_params(prompt="move", params={"duration_sec": 8.0}, input_paths=[img])

    # 4. LTX-2.5 enforces num_frames % 8 == 1 & w/h % 32 == 0
    lw = LTX25Worker(gpu_id=10, settings=settings, dry_run=True)
    ok_ltx = lw.validate_params(prompt="clip", params={"width": 768, "height": 1280, "num_frames": 97}, input_paths=[img])
    assert ok_ltx["num_frames"] == 97
    with pytest.raises(ValueError, match="num_frames % 8 == 1"):
        lw.validate_params(prompt="clip", params={"width": 768, "height": 1280, "num_frames": 96}, input_paths=[img])
    with pytest.raises(ValueError, match="divisible by 32"):
        lw.validate_params(prompt="clip", params={"width": 720, "height": 1280, "num_frames": 97}, input_paths=[img])

    # 5. MiniMax H3 enforces valid exec_mode
    hw = MiniMaxH3Worker(gpu_id=11, settings=settings, dry_run=True)
    assert hw.validate_params(prompt="ref", params={"exec_mode": "cpu_offload_encoder"}, input_paths=[img])["ref_count"] == 1
    assert hw.validate_params(prompt="ref", params={"exec_mode": "int8_convrot"}, input_paths=[img])["exec_mode"] == "int8_convrot"
    with pytest.raises(ValueError, match="exec_mode"):
        hw.validate_params(prompt="ref", params={"exec_mode": "invalid"}, input_paths=[img])

    # 6. AudioWorker enforces non-empty text & valid speed
    aw = AudioWorker(gpu_id=15, settings=settings, dry_run=True)
    with pytest.raises(ValueError, match="narration text"):
        aw.validate_params(prompt="", params={}, input_paths=[])
    with pytest.raises(ValueError, match="speed"):
        aw.validate_params(prompt="你好", params={"speed": 3.0}, input_paths=[])


@pytest.mark.parametrize("worker_cls,script_name,expected_ext", ALL_WORKERS)
def test_each_worker_standalone_smoke_test_cli(tmp_path, worker_cls, script_name, expected_ext):
    img = _make_input_png(tmp_path / "input.png")
    out_file = tmp_path / f"smoke_{script_name}.{expected_ext}"

    cmd = [
        sys.executable,
        str(SERVER_DIR / "workers" / script_name),
        "--smoke-test",
        "--dry-run",
        "--gpu-id",
        "0",
        "--input",
        str(img),
        "--out",
        str(out_file),
    ]
    if script_name == "worker_video_wan22.py":
        cmd += ["--params-json", json.dumps({"width": 320, "height": 176, "fps": 16, "duration_sec": 1.0})]
    elif script_name == "worker_video_ltx25.py":
        cmd += ["--params-json", json.dumps({"width": 320, "height": 192, "num_frames": 17, "fps": 16})]
    elif script_name == "worker_video_h3.py":
        cmd += ["--params-json", json.dumps({"width": 320, "height": 176, "fps": 16, "duration_sec": 1.0})]
    elif script_name in {"worker_edit.py", "worker_t2i.py"}:
        cmd += ["--params-json", json.dumps({"width": 256, "height": 256})]

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    report = json.loads(proc.stdout)
    assert report["model_id"] == worker_cls.default_model_id
    assert "infer_sec" in report and report["infer_sec"] >= 0.0
    assert "peak_vram_gb" in report
    assert report["output_ext"] == expected_ext
    assert Path(report["output_path"]).exists()
    assert Path(report["output_path"]).stat().st_size > 0

    if script_name == "worker_audio.py":
        ts_path = Path(report["extra_files"]["timestamps"])
        assert ts_path.exists()
        ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
        assert len(ts_data["words"]) > 0
    elif script_name == "worker_edit.py":
        assert Path(report["extra_files"]["cutout"]).exists()
    elif expected_ext == "mp4":
        assert Path(report["extra_files"]["last_frame"]).exists()


def test_base_worker_cluster_integration(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path, monkeypatch)
    fake_r = fakeredis.FakeRedis(decode_responses=True)

    # Connect Wan2.2 worker in dry-run mode to FakeRedis cluster
    w_wan = Wan22Worker(gpu_id=0, settings=settings, dry_run=True)
    w_wan.connect_cluster(fake_r)

    # Upload an input image into shared AssetStorage
    buf = io.BytesIO()
    Image.new("RGB", (320, 176), (80, 100, 160)).save(buf, format="PNG")
    in_asset = w_wan.storage.save_bytes(buf.getvalue(), "png", original_name="front.png")

    sub = w_wan.scheduler.submit_batch(
        project_id="proj_worker_e2e",
        priority=Priority.P1,
        use_cache=True,
        tasks=[
            {
                "task_type": "i2v",
                "model_id": "wan22",
                "input_asset_ids": [in_asset["asset_id"]],
                "prompt": "slow dolly in",
                "params": {"mode": "draft", "width": 320, "height": 176, "fps": 16, "duration_sec": 1.0},
                "seed": 123,
            }
        ],
        owner="alice",
        source_ip="127.0.0.1",
    )
    res = w_wan.run_once()
    assert res is not None
    assert res["status"] == "succeeded"
    assert res["output_asset_id"] is not None
    assert res["contact_sheet_id"] is not None
    assert "last_frame_asset_id" in res["extra_outputs"]
    assert res["infer_sec"] >= 0.0
    assert sub["queued_count"] == 1

    # Verify heartbeat recorded
    hb = fake_r.hgetall("worker:gpu:0")
    assert hb["pool"] == "video_wan22"
    assert hb["status"] == "online"


def test_video_utils_handles_float32_frames(tmp_path):
    numpy = pytest.importorskip("numpy")
    from workers._video_utils import export_frames_to_mp4, save_last_frame

    frames = [numpy.full((64, 64, 3), 0.5, dtype=numpy.float32) for _ in range(4)]
    mp4_path = tmp_path / "f32.mp4"
    last_png = tmp_path / "f32_last.png"

    export_frames_to_mp4(frames, mp4_path, fps=8)
    save_last_frame(frames, last_png)

    assert mp4_path.exists() and mp4_path.stat().st_size > 0
    assert last_png.exists()
    with Image.open(last_png) as im:
        assert im.mode == "RGB"
        assert im.size == (64, 64)


def test_edit_worker_pixel_lock_and_canvas_placement():
    numpy = pytest.importorskip("numpy")
    from workers.worker_edit import (
        _adaptive_feather_radius,
        _composite_preserved_subject,
        _place_subject_on_canvas,
    )

    assert _adaptive_feather_radius((150, 132), 4) == 1
    assert _adaptive_feather_radius((1024, 1024), 4) == 3

    # Build a synthetic RGBA product (solid blue square in center of transparent canvas)
    rgba = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    prod = Image.new("RGBA", (200, 200), (12, 34, 56, 255))
    rgba.paste(prod, (100, 100))

    placed_rgba, working_rgb = _place_subject_on_canvas(rgba, canvas_w=720, canvas_h=1280)
    assert placed_rgba.size == (720, 1280)
    assert working_rgb.size == (720, 1280)

    # Simulate an edit model that completely ruined/changed the whole frame to solid red
    ruined_bg = Image.new("RGB", (720, 1280), (255, 0, 0))
    locked = _composite_preserved_subject(ruined_bg, placed_rgba, edge_feather_px=1, ambient_tint_strength=0.08)
    locked_arr = numpy.asarray(locked)
    placed_arr = numpy.asarray(placed_rgba)

    # Center pixel of product MUST be 100% pixel-identical to original product color
    cy = int(round(1280 * 0.58))
    cx = 720 // 2
    assert tuple(locked_arr[cy, cx]) == (12, 34, 56)
    # Corner pixel outside product MUST remain the generated studio background color
    assert tuple(locked_arr[10, 10]) == (255, 0, 0)
    # Subject occupies vertical safe zone (not squeezed tiny or clipped off edge)
    alpha = placed_arr[..., 3]
    assert alpha.max() == 255
    assert int((alpha > 0).sum()) > 100_000
