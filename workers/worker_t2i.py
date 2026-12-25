"""t2i_pool worker: Qwen-Image pure text-to-image generation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "workers"

from PIL import Image, ImageDraw

from .base_worker import BaseWorker, InferenceResult, _try_import_torch, run_worker_cli


class T2IWorker(BaseWorker):
    pool_name = "t2i"
    default_model_id = "qwen-image"
    worker_label = "t2i"

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.pipe: Any = None

    def load_model(self) -> None:
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required in real GPU mode (use --dry-run on non-GPU hosts).")
        from diffusers import DiffusionPipeline  # type: ignore

        self.pipe = DiffusionPipeline.from_pretrained(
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
        if not prompt.strip():
            raise ValueError("t2i worker requires a non-empty prompt.")
        width = int(params.get("width", 1024))
        height = int(params.get("height", 1024))
        if width < 256 or height < 256 or width % 8 != 0 or height % 8 != 0:
            raise ValueError(f"width/height must be >= 256 and divisible by 8 (got {width}x{height})")
        steps = int(params.get("steps", 28))
        cfg = float(params.get("cfg", 4.0))
        if steps < 1 or steps > 100:
            raise ValueError(f"steps must be in [1, 100], got {steps}")
        return {"width": width, "height": height, "steps": steps, "cfg": cfg}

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
        out_path = work_dir / "t2i.png"
        if self.dry_run:
            img = Image.new("RGB", (params["width"], params["height"]), (15, 23, 42))
            draw = ImageDraw.Draw(img)
            draw.text((24, 24), f"[DRY-RUN T2I] seed={seed}\n{prompt[:60]}", fill=(56, 189, 248))
            img.save(out_path, format="PNG")
            return InferenceResult(output_path=out_path, output_ext="png")

        torch = _try_import_torch()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        call_kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "width": params["width"],
            "height": params["height"],
            "num_inference_steps": params["steps"],
            "generator": generator,
        }
        if negative_prompt:
            call_kwargs["negative_prompt"] = negative_prompt
            call_kwargs["true_cfg_scale"] = params["cfg"]
        out = self.pipe(**call_kwargs)
        out.images[0].save(out_path, format="PNG")
        return InferenceResult(output_path=out_path, output_ext="png")


def main() -> int:
    return run_worker_cli(
        T2IWorker,
        description="t2i_pool worker: Qwen-Image text-to-image generation",
        default_prompt="Minimalist dark slate commercial photography backdrop, soft rim light, no text",
    )


if __name__ == "__main__":
    raise SystemExit(main())
