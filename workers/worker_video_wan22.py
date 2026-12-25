"""video_wan22 worker: Wan2.2-I2V-A14B-Diffusers (BF16, first/last frame, 4-step LoRA draft & 24-step final)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "workers"

from PIL import Image

from ._video_utils import export_frames_to_mp4, save_last_frame, write_dry_run_mp4
from .base_worker import BaseWorker, InferenceResult, _try_import_torch, run_worker_cli


class Wan22Worker(BaseWorker):
    pool_name = "video_wan22"
    default_model_id = "wan22"
    worker_label = "video_wan22"

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.pipe: Any = None
        self._lora_loaded = False
        self.lora_path = os.getenv("VF_WAN22_LORA_PATH", "").strip()

    def load_model(self) -> None:
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required in real GPU mode (use --dry-run on non-GPU hosts).")
        from diffusers import WanImageToVideoPipeline  # type: ignore

        self.pipe = WanImageToVideoPipeline.from_pretrained(
            str(self.model_dir),
            torch_dtype=torch.bfloat16,
        ).to("cuda")

    def _lora_available(self) -> bool:
        return bool(self.lora_path) and Path(self.lora_path).exists()

    def _configure_lora(self, mode: str, lora_strength: float) -> None:
        if mode == "draft" and self._lora_available():
            if not self._lora_loaded:
                self.pipe.load_lora_weights(self.lora_path, adapter_name="lightning")
                self._lora_loaded = True
            if hasattr(self.pipe, "set_adapters"):
                self.pipe.set_adapters(["lightning"], adapter_weights=[lora_strength])
        elif self._lora_loaded and hasattr(self.pipe, "disable_lora"):
            self.pipe.disable_lora()

    def validate_params(
        self,
        *,
        prompt: str,
        params: Dict[str, Any],
        input_paths: List[Path],
    ) -> Dict[str, Any]:
        mode = str(params.get("mode", "final")).lower()
        if mode not in {"draft", "final"}:
            raise ValueError(f"Wan2.2 mode must be 'draft' or 'final', got '{mode}'")

        fps = int(params.get("fps", 16))
        duration_sec = float(params.get("duration_sec", 5.0))
        if duration_sec <= 0 or duration_sec > 5.0:
            raise ValueError(
                f"Wan2.2 single-shot duration_sec must be in (0, 5.0] (use tail-frame relay for longer shots), got {duration_sec}"
            )

        expected_frames = int(round(fps * duration_sec)) + 1
        num_frames = int(params.get("num_frames", expected_frames))
        if num_frames != expected_frames:
            raise ValueError(
                f"Wan2.2 frame count violation: num_frames ({num_frames}) must equal FPS * Seconds + 1 ({expected_frames})"
            )

        width = int(params.get("width", 720))
        height = int(params.get("height", 1280))
        if width % 16 != 0 or height % 16 != 0:
            raise ValueError(f"Wan2.2 width/height must be multiples of 16 (got {width}x{height})")

        default_steps = 4 if mode == "draft" else 24
        default_cfg = 1.0 if mode == "draft" else 5.0
        steps = int(params.get("steps", default_steps))
        cfg = float(params.get("cfg", default_cfg))
        lora_strength = float(params.get("lora_strength", 1.0 if mode == "draft" else 0.0))

        if not input_paths and not self.dry_run:
            raise ValueError("Wan2.2 I2V requires at least 1 input keyframe image (first_frame).")
        # A 4-step draft is only meaningful with the Lightning LoRA; without it the base
        # model at 4 steps / CFG 1.0 produces mush, so refuse instead of running it.
        if mode == "draft" and not self.dry_run and not self._lora_available():
            raise ValueError(
                "Wan2.2 draft mode needs the LightX2V 4-step Lightning LoRA, but none is configured. "
                "Set VF_WAN22_LORA_PATH to the LoRA directory (or use mode='final'). "
                f"Currently VF_WAN22_LORA_PATH={self.lora_path!r}"
            )

        return {
            "mode": mode,
            "fps": fps,
            "duration_sec": duration_sec,
            "num_frames": num_frames,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "lora_strength": lora_strength,
            "has_last_frame": len(input_paths) >= 2,
        }

    def run_inference(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        params: Dict[str, Any],
        seed: int,
        input_paths: List[Path],
        work_dir: Path,
    ) -> InferenceResult:
        out_mp4 = work_dir / "wan22.mp4"
        last_png = work_dir / "last_frame.png"

        if self.dry_run:
            write_dry_run_mp4(
                out_mp4,
                width=params["width"],
                height=params["height"],
                fps=params["fps"],
                duration_sec=params["duration_sec"],
                color_hex="0x2563eb" if params["mode"] == "final" else "0x0ea5e9",
            )
            Image.new("RGB", (320, 180), (37, 99, 235)).save(last_png, format="PNG")
            return InferenceResult(
                output_path=out_mp4,
                output_ext="mp4",
                extra_files={"last_frame": (last_png, "png")},
                extra_metadata={"num_frames": params["num_frames"], "mode": params["mode"]},
            )

        torch = _try_import_torch()
        self._configure_lora(params["mode"], params["lora_strength"])

        first_frame = Image.open(input_paths[0]).convert("RGB").resize((params["width"], params["height"]))
        last_frame: Optional[Image.Image] = None
        if len(input_paths) >= 2:
            last_frame = Image.open(input_paths[1]).convert("RGB").resize((params["width"], params["height"]))

        generator = torch.Generator(device="cuda").manual_seed(seed)
        call_kwargs: Dict[str, Any] = {
            "image": first_frame,
            "prompt": prompt,
            "negative_prompt": negative_prompt or None,
            "num_frames": params["num_frames"],
            "width": params["width"],
            "height": params["height"],
            "num_inference_steps": params["steps"],
            "guidance_scale": params["cfg"],
            "generator": generator,
        }
        if last_frame is not None:
            call_kwargs["last_image"] = last_frame

        output = self.pipe(**call_kwargs)
        frames = output.frames[0]
        export_frames_to_mp4(frames, out_mp4, fps=params["fps"])
        save_last_frame(frames, last_png)

        return InferenceResult(
            output_path=out_mp4,
            output_ext="mp4",
            extra_files={"last_frame": (last_png, "png")},
            extra_metadata={"num_frames": params["num_frames"], "mode": params["mode"]},
        )


def main() -> int:
    return run_worker_cli(
        Wan22Worker,
        description="video_wan22 worker: Wan2.2-I2V-A14B-Diffusers (4-step draft / 24-step final)",
        default_prompt="[Slow dolly-in] Locked smart lock body and logo, subtle metallic light sweep, soft studio key light from top-left, 85mm macro lens",
    )


if __name__ == "__main__":
    raise SystemExit(main())
