"""Shared helper utilities for video workers (dry-run clip & last-frame export)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, List

from PIL import Image

from postproc.contact_sheet import find_ffmpeg_bin


def write_dry_run_mp4(
    output_path: Path,
    *,
    width: int,
    height: int,
    fps: int,
    duration_sec: float,
    color_hex: str = "0x1d4ed8",
) -> Path:
    ffmpeg = find_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required for dry-run video synthesis")
    dur = max(min(duration_sec, 2.0), 0.5)
    # Keep dry-run resolution modest if huge while preserving aspect ratio.
    scale_w = width if width <= 640 else 640
    scale_h = max(2, int(round((height / max(width, 1)) * scale_w / 2.0)) * 2)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color_hex}:s={scale_w}x{scale_h}:d={dur:.2f}:r={max(fps, 8)}",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        str(output_path),
    ]
    subprocess.run(cmd, capture_output=True, timeout=30, check=True)
    return output_path


def _to_uint8_rgb(frame: Any) -> Any:
    import numpy as np  # type: ignore

    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0) * 255.0
        arr = np.rint(arr).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr


def export_frames_to_mp4(frames: List[Any], output_path: Path, fps: int) -> Path:
    """Export list of PIL Images or numpy RGB frames (uint8 or float [0,1]) to H.264 MP4."""
    import imageio.v2 as imageio  # type: ignore

    with imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(_to_uint8_rgb(frame))
    return output_path


def save_last_frame(frames: List[Any], last_frame_path: Path) -> Path:
    last = frames[-1]
    if isinstance(last, Image.Image):
        last.convert("RGB").save(last_frame_path, format="PNG")
    else:
        Image.fromarray(_to_uint8_rgb(last)).convert("RGB").save(last_frame_path, format="PNG")
    return last_frame_path
