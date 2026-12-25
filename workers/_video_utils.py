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


def export_frames_to_mp4(frames: List[Any], output_path: Path, fps: int) -> Path:
    """Export list of PIL Images or numpy RGB frames to H.264 MP4 via diffusers/imageio."""
    import imageio.v2 as imageio  # type: ignore
    import numpy as np  # type: ignore

    arrays = [np.asarray(f.convert("RGB")) if isinstance(f, Image.Image) else np.asarray(f) for f in frames]
    with imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for arr in arrays:
            writer.append_data(arr)
    return output_path


def save_last_frame(frames: List[Any], last_frame_path: Path) -> Path:
    last = frames[-1]
    if isinstance(last, Image.Image):
        last.convert("RGB").save(last_frame_path, format="PNG")
    else:
        Image.fromarray(last).convert("RGB").save(last_frame_path, format="PNG")
    return last_frame_path
