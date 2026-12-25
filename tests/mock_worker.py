"""Mock GPU Worker for Phase 1 end-to-end testing without 16 physical cards."""

from __future__ import annotations

import io
import json
import subprocess
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

from gateway.scheduler import FairScheduler
from gateway.storage import AssetStorage
from postproc.contact_sheet import find_ffmpeg_bin, generate_video_contact_sheet


def _make_png_bytes(color: tuple[int, int, int], text: str) -> bytes:
    img = Image.new("RGB", (320, 180), color)
    draw = ImageDraw.Draw(img)
    draw.text((12, 76), text[:32], fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    n_frames = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _make_mp4_bytes(color_hex: str, tmp_dir: Path, name: str) -> bytes:
    ffmpeg = find_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required to synthesize test MP4")
    out_path = tmp_dir / f"{name}.mp4"
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color_hex}:s=320x180:d=1.2:r=10",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        str(out_path),
    ]
    subprocess.run(cmd, capture_output=True, timeout=30, check=True)
    return out_path.read_bytes()


COLOR_PALETTE = [
    (37, 99, 235),
    (16, 185, 129),
    (217, 119, 6),
    (190, 24, 93),
    (109, 40, 217),
]
HEX_PALETTE = ["0x2563eb", "0x10b981", "0xd97706", "0xbe185d"]


class MockWorkerPool:
    """Simulates all 16 GPU workers against a FairScheduler instance."""

    def __init__(self, scheduler: FairScheduler, storage: AssetStorage, tmp_dir: Path):
        self.scheduler = scheduler
        self.storage = storage
        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self._counter = 0

    def register_all_heartbeats(self, status: str = "online") -> None:
        for card in self.scheduler.settings.cards:
            pool_cfg = self.scheduler.settings.pools[card.pool]
            self.scheduler.record_heartbeat(
                gpu_id=card.gpu_id,
                pool=card.pool,
                model_id=pool_cfg.default_model_id,
                status=status,
                vram_used_gb=24.0,
                vram_total_gb=96.0,
                peak_vram_gb=28.5,
            )

    def process_one(self, pool: str, gpu_id: int) -> Optional[Dict[str, Any]]:
        task = self.scheduler.dequeue_task(pool, gpu_id)
        if task is None:
            return None

        self._counter += 1
        idx = self._counter
        start = time.perf_counter()
        self.scheduler.record_heartbeat(
            gpu_id=gpu_id,
            pool=pool,
            model_id=task["model_id"],
            status="busy",
            current_task_id=task["task_id"],
            current_project_id=task["project_id"],
            vram_used_gb=48.0,
            vram_total_gb=96.0,
            peak_vram_gb=52.0,
        )

        extra_outputs: Dict[str, Any] = {}
        contact_sheet_id: Optional[str] = None
        if pool.startswith("video_"):
            data = _make_mp4_bytes(HEX_PALETTE[idx % len(HEX_PALETTE)], self.tmp_dir, task["task_id"])
            saved = self.storage.save_bytes(data, "mp4", original_name=f"{task['task_id']}.mp4")
            peak_vram = 54.2 if task["model_id"] == "wan22" else (46.8 if task["model_id"] == "ltx25" else 78.4)
            mp4_file = self.tmp_dir / f"{task['task_id']}.mp4"
            if mp4_file.exists():
                cs_file = self.tmp_dir / f"{task['task_id']}_cs.jpg"
                generate_video_contact_sheet(mp4_file, cs_file, num_frames=6, label=task["model_id"])
                if cs_file.exists():
                    contact_sheet_id = self.storage.save_file(cs_file, ext="jpg", original_name=cs_file.name)["asset_id"]
        elif pool == "audio":
            wav = _make_wav_bytes()
            saved = self.storage.save_bytes(wav, "wav", original_name=f"{task['task_id']}.wav")
            ts_bytes = json.dumps(
                {"text": task.get("prompt") or "hello", "words": [{"word": "hello", "start_ms": 0, "end_ms": 200}]},
                ensure_ascii=False,
            ).encode("utf-8")
            ts_saved = self.storage.save_bytes(ts_bytes, "json", original_name=f"{task['task_id']}.json")
            extra_outputs["timestamps_asset_id"] = ts_saved["asset_id"]
            peak_vram = 9.5
        else:
            label = f"{task['model_id']} seed={task.get('seed')}"
            png = _make_png_bytes(COLOR_PALETTE[idx % len(COLOR_PALETTE)], label)
            saved = self.storage.save_bytes(png, "png", original_name=f"{task['task_id']}.png")
            peak_vram = 29.3

        infer_sec = max(time.perf_counter() - start, 0.01)
        updated = self.scheduler.complete_task(
            task["task_id"],
            output_asset_id=saved["asset_id"],
            contact_sheet_id=contact_sheet_id,
            infer_sec=infer_sec,
            peak_vram_gb=peak_vram,
            extra_outputs=extra_outputs,
            gpu_id=gpu_id,
        )
        self.scheduler.record_heartbeat(
            gpu_id=gpu_id,
            pool=pool,
            model_id=task["model_id"],
            status="online",
            vram_used_gb=24.0,
            vram_total_gb=96.0,
            peak_vram_gb=peak_vram,
        )
        return updated

    def drain_all(self) -> List[Dict[str, Any]]:
        done: List[Dict[str, Any]] = []
        pool_to_gpu: Dict[str, int] = {}
        for card in self.scheduler.settings.cards:
            pool_to_gpu.setdefault(card.pool, card.gpu_id)

        while True:
            progressed = False
            for pool, gpu_id in pool_to_gpu.items():
                res = self.process_one(pool, gpu_id)
                if res is not None:
                    done.append(res)
                    progressed = True
            if not progressed:
                break
        return done
