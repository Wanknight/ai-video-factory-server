"""video_h3 worker: MiniMax H3-Base (multi-image ref, CPU-offload encoder or INT8_convrot)."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "workers"

from PIL import Image

from ._video_utils import export_frames_to_mp4, save_last_frame, write_dry_run_mp4
from .base_worker import BaseWorker, InferenceResult, _try_import_torch, run_worker_cli

VALID_EXEC_MODES = {"cpu_offload_encoder", "int8_convrot"}


class MiniMaxH3Worker(BaseWorker):
    pool_name = "video_h3"
    default_model_id = "h3"
    worker_label = "video_h3"

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.exec_mode = os.getenv("VF_H3_EXEC_MODE", "cpu_offload_encoder").strip().lower()
        self.pipe: Any = None
        self.text_encoder: Any = None

    def load_model(self) -> None:
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required in real GPU mode (use --dry-run on non-GPU hosts).")
        if self.exec_mode not in VALID_EXEC_MODES:
            raise ValueError(f"VF_H3_EXEC_MODE must be one of {sorted(VALID_EXEC_MODES)}, got '{self.exec_mode}'")

        from diffusers import DiffusionPipeline  # type: ignore

        if self.exec_mode == "cpu_offload_encoder":
            # Load pipeline components with text encoder on CPU RAM so 66GB BF16 backbone fits in 96GB HBM.
            self.pipe = DiffusionPipeline.from_pretrained(
                str(self.model_dir),
                torch_dtype=torch.bfloat16,
            )
            if hasattr(self.pipe, "text_encoder") and self.pipe.text_encoder is not None:
                self.text_encoder = self.pipe.text_encoder.to("cpu")
                self.pipe.text_encoder = None
            if hasattr(self.pipe, "transformer") and self.pipe.transformer is not None:
                self.pipe.transformer.to("cuda")
            if hasattr(self.pipe, "vae") and self.pipe.vae is not None:
                self.pipe.vae.to("cuda")
        else:
            # INT8_convrot full-resident mode.
            self.pipe = DiffusionPipeline.from_pretrained(
                str(self.model_dir),
                torch_dtype=torch.bfloat16,
            ).to("cuda")

    def validate_params(
        self,
        *,
        prompt: str,
        params: Dict[str, Any],
        input_paths: List[Path],
    ) -> Dict[str, Any]:
        exec_mode = str(params.get("exec_mode", self.exec_mode)).lower()
        if exec_mode not in VALID_EXEC_MODES:
            raise ValueError(f"MiniMax H3 exec_mode must be one of {sorted(VALID_EXEC_MODES)}, got '{exec_mode}'")
        width = int(params.get("width", 720))
        height = int(params.get("height", 1280))
        if width % 16 != 0 or height % 16 != 0:
            raise ValueError(f"MiniMax H3 width/height must be multiples of 16 (got {width}x{height})")
        fps = int(params.get("fps", 16))
        duration_sec = float(params.get("duration_sec", 5.0))
        num_frames = int(params.get("num_frames", int(round(fps * duration_sec)) + 1))
        steps = int(params.get("steps", 24))
        cfg = float(params.get("cfg", 4.5))
        return {
            "exec_mode": exec_mode,
            "width": width,
            "height": height,
            "fps": fps,
            "duration_sec": duration_sec,
            "num_frames": num_frames,
            "steps": steps,
            "cfg": cfg,
            "ref_count": len(input_paths),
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
        out_mp4 = work_dir / "h3.mp4"
        last_png = work_dir / "last_frame.png"

        if self.dry_run:
            write_dry_run_mp4(
                out_mp4,
                width=params["width"],
                height=params["height"],
                fps=params["fps"],
                duration_sec=params["duration_sec"],
                color_hex="0xd97706",
            )
            Image.new("RGB", (320, 180), (217, 119, 6)).save(last_png, format="PNG")
            return InferenceResult(
                output_path=out_mp4,
                output_ext="mp4",
                extra_files={"last_frame": (last_png, "png")},
                extra_metadata={"exec_mode": params["exec_mode"], "ref_count": params["ref_count"]},
            )

        torch = _try_import_torch()
        ref_images = [Image.open(p).convert("RGB") for p in input_paths]
        generator = torch.Generator(device="cuda").manual_seed(seed)

        if params["exec_mode"] == "cpu_offload_encoder" and self.text_encoder is not None:
            # Stage 1: temporarily move Qwen3-VL-32B encoder to GPU -> encode -> offload back to CPU RAM.
            self.text_encoder.to("cuda")
            try:
                self.pipe.text_encoder = self.text_encoder
                with torch.inference_mode():
                    if hasattr(self.pipe, "encode_prompt"):
                        prompt_embeds = self.pipe.encode_prompt(prompt=prompt, negative_prompt=negative_prompt or None)
                    else:
                        prompt_embeds = None
            finally:
                self.pipe.text_encoder = None
                self.text_encoder.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()

            call_kwargs: Dict[str, Any] = {
                "num_frames": params["num_frames"],
                "width": params["width"],
                "height": params["height"],
                "num_inference_steps": params["steps"],
                "guidance_scale": params["cfg"],
                "generator": generator,
            }
            if ref_images:
                call_kwargs["image"] = ref_images if len(ref_images) > 1 else ref_images[0]
            if isinstance(prompt_embeds, dict):
                call_kwargs.update(prompt_embeds)
            else:
                call_kwargs["prompt"] = prompt
            output = self.pipe(**call_kwargs)
        else:
            call_kwargs = {
                "prompt": prompt,
                "negative_prompt": negative_prompt or None,
                "num_frames": params["num_frames"],
                "width": params["width"],
                "height": params["height"],
                "num_inference_steps": params["steps"],
                "guidance_scale": params["cfg"],
                "generator": generator,
            }
            if ref_images:
                call_kwargs["image"] = ref_images if len(ref_images) > 1 else ref_images[0]
            output = self.pipe(**call_kwargs)

        frames = output.frames[0]
        export_frames_to_mp4(frames, out_mp4, fps=params["fps"])
        save_last_frame(frames, last_png)

        return InferenceResult(
            output_path=out_mp4,
            output_ext="mp4",
            extra_files={"last_frame": (last_png, "png")},
            extra_metadata={"exec_mode": params["exec_mode"], "ref_count": params["ref_count"]},
        )


def main() -> int:
    return run_worker_cli(
        MiniMaxH3Worker,
        description="video_h3 worker: MiniMax H3-Base (cpu_offload_encoder / int8_convrot)",
        default_prompt="Multi-ref smart lock commercial shot, locked geometry and brand logo",
    )


if __name__ == "__main__":
    raise SystemExit(main())
