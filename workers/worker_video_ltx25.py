"""video_ltx25 worker: LTX-2.5 Distilled BF16 (native audio-video sync / multi-shot)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "workers"

from PIL import Image

from ._video_utils import export_frames_to_mp4, save_last_frame, write_dry_run_mp4
from .base_worker import BaseWorker, InferenceResult, _try_import_torch, run_worker_cli


class LTX25Worker(BaseWorker):
    pool_name = "video_ltx25"
    default_model_id = "ltx25"
    worker_label = "video_ltx25"

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.pipe: Any = None

    def load_model(self) -> None:
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required in real GPU mode (use --dry-run on non-GPU hosts).")
        from diffusers import LTX2ImageToVideoPipeline  # type: ignore

        if not (self.model_dir / "model_index.json").exists():
            # Single-file ComfyUI layout detected (diffusion_models/, text_encoders/, vae/).
            dm_files = sorted((self.model_dir / "diffusion_models").glob("*.safetensors"))
            if not dm_files:
                raise RuntimeError(f"No model_index.json or diffusion_models/*.safetensors found in {self.model_dir}")
            self.pipe = LTX2ImageToVideoPipeline.from_single_file(
                str(dm_files[0]),
                dtype=torch.bfloat16,
            ).to("cuda")
            return

        self.pipe = LTX2ImageToVideoPipeline.from_pretrained(
            str(self.model_dir),
            dtype=torch.bfloat16,
        ).to("cuda")

    def validate_params(
        self,
        *,
        prompt: str,
        params: Dict[str, Any],
        input_paths: List[Path],
    ) -> Dict[str, Any]:
        width = int(params.get("width", 768))
        height = int(params.get("height", 1280))
        num_frames = int(params.get("num_frames", 97))
        fps = int(params.get("fps", 24))
        steps = int(params.get("steps", 8))
        cfg = float(params.get("cfg", 1.0))

        # Mandatory LTX-2.5 geometric & temporal assertions per spec.
        if width % 32 != 0 or height % 32 != 0:
            raise ValueError(
                f"LTX-2.5 requires width and height divisible by 32 (got {width}x{height})"
            )
        if num_frames < 1 or num_frames % 8 != 1:
            raise ValueError(
                f"LTX-2.5 requires num_frames % 8 == 1 (e.g. 49, 65, 81, 97, 121), got {num_frames}"
            )
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")

        return {
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
            "steps": steps,
            "cfg": cfg,
            "native_audio": bool(params.get("native_audio", True)),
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
        out_mp4 = work_dir / "ltx25.mp4"
        last_png = work_dir / "last_frame.png"

        if self.dry_run:
            dur = params["num_frames"] / max(params["fps"], 1)
            write_dry_run_mp4(
                out_mp4,
                width=params["width"],
                height=params["height"],
                fps=params["fps"],
                duration_sec=dur,
                color_hex="0x10b981",
            )
            Image.new("RGB", (320, 180), (16, 185, 129)).save(last_png, format="PNG")
            return InferenceResult(
                output_path=out_mp4,
                output_ext="mp4",
                extra_files={"last_frame": (last_png, "png")},
                extra_metadata={"num_frames": params["num_frames"], "native_audio": params["native_audio"]},
            )

        torch = _try_import_torch()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        call_kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt or None,
            "width": params["width"],
            "height": params["height"],
            "num_frames": params["num_frames"],
            "frame_rate": float(params["fps"]),
            "num_inference_steps": params["steps"],
            "guidance_scale": params["cfg"],
            "generator": generator,
        }
        if input_paths:
            call_kwargs["image"] = Image.open(input_paths[0]).convert("RGB").resize((params["width"], params["height"]))

        output = self.pipe(**call_kwargs)
        frames = output.frames[0]
        export_frames_to_mp4(frames, out_mp4, fps=params["fps"])
        save_last_frame(frames, last_png)

        return InferenceResult(
            output_path=out_mp4,
            output_ext="mp4",
            extra_files={"last_frame": (last_png, "png")},
            extra_metadata={"num_frames": params["num_frames"], "native_audio": params["native_audio"]},
        )


def main() -> int:
    return run_worker_cli(
        LTX25Worker,
        description="video_ltx25 worker: LTX-2.5 Distilled BF16 (num_frames%8==1, w/h%32==0)",
        default_prompt="Cinematic product shot of brushed aluminum smart lock with subtle light sweep",
    )


if __name__ == "__main__":
    raise SystemExit(main())
