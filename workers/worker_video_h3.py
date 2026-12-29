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
        self._manual_swap = False

    def load_model(self) -> None:
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required in real GPU mode (use --dry-run on non-GPU hosts).")
        if self.exec_mode not in VALID_EXEC_MODES:
            raise ValueError(f"VF_H3_EXEC_MODE must be one of {sorted(VALID_EXEC_MODES)}, got '{self.exec_mode}'")

        workflow = os.getenv("VF_H3_WORKFLOW", "fl2va").strip().lower() or "fl2va"
        if workflow not in {"t2va", "fl2va", "ref2va"}:
            raise ValueError(f"VF_H3_WORKFLOW must be one of t2va/fl2va/ref2va, got '{workflow}'")

        from diffusers import ModularPipeline  # type: ignore

        # MiniMax-H3 is modular-only in diffusers 0.41.0 (guidance-distilled, no CFG/negative_prompt).
        self.pipe = ModularPipeline.from_pretrained(str(self.model_dir), workflow=workflow)
        self.pipe.load_components(dtype=torch.bfloat16)
        self.workflow = workflow

        if self.exec_mode == "cpu_offload_encoder":
            # text_encoder (~63GB) + transformer (~62GB) > 96GB HBM!
            # Place ONLY lightweight/video components on CUDA; keep text_encoder on CPU RAM
            # so we NEVER call pipe.to("cuda") across both 60GB+ giants simultaneously.
            self.text_encoder = getattr(self.pipe, "text_encoder", None)
            if hasattr(self.pipe, "enable_model_cpu_offload"):
                self.pipe.enable_model_cpu_offload()
                self.text_encoder = None
            elif hasattr(self.pipe, "enable_sequential_cpu_offload"):
                self.pipe.enable_sequential_cpu_offload()
                self.text_encoder = None
            else:
                # Manual swap strategy (1.5TB host RAM makes keeping 63GB encoder on CPU trivial).
                for comp_name in ("text_encoder", "transformer", "transformer_ref", "vae", "audio_vae"):
                    comp = getattr(self.pipe, comp_name, None)
                    if comp is not None and hasattr(comp, "to"):
                        comp.to("cpu")
                for comp_name in ("vae", "audio_vae"):
                    comp = getattr(self.pipe, comp_name, None)
                    if comp is not None and hasattr(comp, "to"):
                        comp.to("cuda")
                self._manual_swap = True
        else:
            if hasattr(self.pipe, "to"):
                self.pipe.to("cuda")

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
        ref_images = [Image.open(p).convert("RGB").resize((params["width"], params["height"])) for p in input_paths]
        generator = torch.Generator(device="cuda").manual_seed(seed)

        # MiniMax-H3 is guidance-distilled: no negative_prompt and no guidance_scale.
        call_kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "num_frames": params["num_frames"],
            "width": params["width"],
            "height": params["height"],
            "num_inference_steps": params["steps"],
            "generator": generator,
        }
        if ref_images:
            call_kwargs["image"] = ref_images if len(ref_images) > 1 else ref_images[0]

        if self._manual_swap and self.text_encoder is not None:
            # Stage 1: move text_encoder (63G) to GPU -> encode -> offload back to CPU RAM
            # Stage 2: move transformer (62G) to GPU -> denoise -> offload back to CPU RAM
            # Never keeps both 60GB+ giants in 96GB HBM at the same time.
            tr = getattr(self.pipe, "transformer", None) or getattr(self.pipe, "transformer_ref", None)
            if tr is not None:
                tr.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

            self.text_encoder.to("cuda")
            try:
                if hasattr(self.pipe, "encode_prompt"):
                    prompt_embeds = self.pipe.encode_prompt(prompt=prompt)
                else:
                    # Run ModularPipeline blocks up to denoise if encode_prompt isn't exposed.
                    prompt_embeds = None
            finally:
                self.text_encoder.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()

            if isinstance(prompt_embeds, dict):
                call_kwargs.update(prompt_embeds)
            if tr is not None:
                tr.to("cuda")
            try:
                output = self.pipe(**call_kwargs)
            finally:
                if tr is not None:
                    tr.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()
        else:
            output = self.pipe(**call_kwargs)
        raw_frames = getattr(output, "frames", None) or getattr(output, "videos", None) or output[0]
        frames = raw_frames[0] if isinstance(raw_frames, (list, tuple)) and raw_frames and isinstance(raw_frames[0], (list, tuple)) else raw_frames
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
