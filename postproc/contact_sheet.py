"""CPU-side FFmpeg 6-frame contact sheet and comparison grid generator."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def find_ffmpeg_bin() -> Optional[str]:
    """Locate ffmpeg from system PATH or imageio_ffmpeg bundle."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def find_ffprobe_bin() -> Optional[str]:
    return shutil.which("ffprobe")


def probe_video_duration(video_path: Path) -> Optional[float]:
    ffprobe = find_ffprobe_bin()
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return max(float(proc.stdout.strip()), 0.0)
    except Exception:
        return None
    return None


def _load_font(size: int = 16) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _extract_frames_ffmpeg(
    video_path: Path,
    num_frames: int,
    tmp_dir: Path,
) -> List[Path]:
    ffmpeg = find_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH or imageio_ffmpeg")

    duration = probe_video_duration(video_path)
    out_pattern = tmp_dir / "frame_%02d.jpg"

    if duration and duration > 0.05:
        fps = max(num_frames / duration, 0.1)
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps:.4f}",
            "-frames:v",
            str(num_frames),
            "-q:v",
            "3",
            str(out_pattern),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            "thumbnail",
            "-frames:v",
            str(num_frames),
            "-q:v",
            "3",
            str(out_pattern),
        ]

    subprocess.run(cmd, capture_output=True, timeout=60, check=True)
    frames = sorted(tmp_dir.glob("frame_*.jpg"))

    # If fewer frames were emitted (e.g. very short clip), duplicate last frame to keep strip uniform.
    if not frames:
        # Fallback: extract at least the very first frame.
        first_frame = tmp_dir / "frame_01.jpg"
        subprocess.run(
            [ffmpeg, "-y", "-i", str(video_path), "-frames:v", "1", "-q:v", "3", str(first_frame)],
            capture_output=True,
            timeout=30,
            check=True,
        )
        frames = [first_frame] if first_frame.exists() else []
    while frames and len(frames) < num_frames:
        frames.append(frames[-1])
    return frames[:num_frames]


def _draw_label_bar(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, text: str, font: ImageFont.ImageFont) -> None:
    draw.rectangle([x, y, x + width, y + 26], fill=(15, 23, 42, 220))
    draw.text((x + 8, y + 5), text[:64], fill=(241, 245, 249), font=font)


def _fit_tile(img: Image.Image, tile_w: int, tile_h: int) -> Image.Image:
    copy = img.convert("RGB")
    copy.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tile_w, tile_h), (15, 23, 42))
    offset_x = (tile_w - copy.width) // 2
    offset_y = (tile_h - copy.height) // 2
    canvas.paste(copy, (offset_x, offset_y))
    return canvas


def generate_video_contact_sheet(
    video_path: Path,
    output_path: Path,
    *,
    num_frames: int = 6,
    tile_width: int = 320,
    tile_height: int = 180,
    label: str = "",
) -> Path:
    """Extract `num_frames` frames from a video and stitch them horizontally into a contact sheet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vf_cs_") as td:
        frame_paths = _extract_frames_ffmpeg(video_path, num_frames, Path(td))
        if not frame_paths:
            raise RuntimeError(f"Failed to extract frames from {video_path}")
        header_h = 28 if label else 0
        canvas = Image.new("RGB", (tile_width * num_frames, tile_height + header_h), (11, 18, 32))
        draw = ImageDraw.Draw(canvas)
        font = _load_font(15)
        if label:
            _draw_label_bar(draw, 0, 0, canvas.width, label, font)
        for idx, fp in enumerate(frame_paths):
            with Image.open(fp) as im:
                tile = _fit_tile(im, tile_width, tile_height)
            canvas.paste(tile, (idx * tile_width, header_h))
        canvas.save(output_path, quality=92)
    return output_path


def generate_contact_sheet(
    media_path: Path,
    output_path: Path,
    *,
    num_frames: int = 6,
    label: str = "",
) -> Path:
    """Build a contact sheet for either video (6-frame strip) or image (resized preview)."""
    ext = media_path.suffix.lower()
    if ext in VIDEO_EXTS:
        return generate_video_contact_sheet(media_path, output_path, num_frames=num_frames, label=label)
    if ext in IMAGE_EXTS:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(media_path) as im:
            tile = _fit_tile(im, 480, 480)
        header_h = 28 if label else 0
        canvas = Image.new("RGB", (tile.width, tile.height + header_h), (11, 18, 32))
        if label:
            draw = ImageDraw.Draw(canvas)
            _draw_label_bar(draw, 0, 0, canvas.width, label, _load_font(15))
        canvas.paste(tile, (0, header_h))
        canvas.save(output_path, quality=92)
        return output_path
    raise ValueError(f"Unsupported media extension for contact sheet: {ext}")


def generate_comparison_grid(
    items: Sequence[Tuple[Path, str]],
    output_path: Path,
    *,
    max_cols: int = 2,
    is_video_strip: bool = False,
) -> Path:
    """Stitch multiple contact sheets or images into a single labeled comparison grid.

    For video contact sheets (`is_video_strip=True`), stacks rows vertically (1 col)
    so all 6 frames per variant align cleanly for side-by-side comparison.
    """
    if not items:
        raise ValueError("Cannot build comparison grid from empty items")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    font = _load_font(15)
    gap = 8
    header_h = 28

    loaded: List[Tuple[Image.Image, str]] = []
    for path, label in items:
        with Image.open(path) as im:
            loaded.append((im.convert("RGB"), label))

    if is_video_strip:
        cols = 1
        tile_w = max(im.width for im, _ in loaded)
        tile_h = max(im.height for im, _ in loaded)
    else:
        cols = max(1, min(max_cols, len(loaded)))
        tile_w = 480
        tile_h = 480

    rows = math.ceil(len(loaded) / cols)
    canvas_w = cols * tile_w + (cols + 1) * gap
    canvas_h = rows * (tile_h + header_h) + (rows + 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    for idx, (im, label) in enumerate(loaded):
        r = idx // cols
        c = idx % cols
        x = gap + c * (tile_w + gap)
        y = gap + r * (tile_h + header_h + gap)
        _draw_label_bar(draw, x, y, tile_w, label, font)
        fitted = _fit_tile(im, tile_w, tile_h)
        canvas.paste(fitted, (x, y + header_h))

    canvas.save(output_path, quality=92)
    return output_path


def build_experiment_visuals(
    variant_media: Sequence[Dict[str, object]],
    work_dir: Path,
    *,
    num_frames: int = 6,
) -> Tuple[List[Tuple[str, Path]], Optional[Path]]:
    """Generate per-variant contact sheets and a combined comparison grid.

    Each item in `variant_media` should contain:
      {"task_id": str, "label": str, "media_path": Path}
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    sheet_outputs: List[Tuple[str, Path]] = []
    grid_items: List[Tuple[Path, str]] = []
    has_video = False

    for idx, item in enumerate(variant_media):
        task_id = str(item["task_id"])
        label = str(item.get("label") or f"v{idx:02d}")
        media_path = Path(str(item["media_path"]))
        if not media_path.exists():
            continue
        ext = media_path.suffix.lower()
        if ext in VIDEO_EXTS:
            has_video = True
            sheet_path = work_dir / f"sheet_{idx:02d}_{task_id}.jpg"
            generate_video_contact_sheet(media_path, sheet_path, num_frames=num_frames, label=label)
            sheet_outputs.append((task_id, sheet_path))
            grid_items.append((sheet_path, label))
        elif ext in IMAGE_EXTS:
            grid_items.append((media_path, label))

    if not grid_items:
        return sheet_outputs, None

    grid_path = work_dir / "comparison_grid.jpg"
    generate_comparison_grid(
        grid_items,
        grid_path,
        max_cols=1 if has_video else min(max(len(grid_items), 1), 4),
        is_video_strip=has_video,
    )
    return sheet_outputs, grid_path
