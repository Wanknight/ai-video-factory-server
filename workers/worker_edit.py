"""edit_pool worker: MIT BiRefNet cutout + Qwen-Image-Edit relighting/background fusion.

COMPLIANCE RED LINE:
  Uses MIT-licensed `ZhengPeng7/BiRefNet` ONLY.
  NEVER use non-commercial CC BY-NC 4.0 `briaai/RMBG-2.0`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "workers"

from PIL import Image, ImageDraw

from .base_worker import BaseWorker, InferenceResult, _try_import_torch, run_worker_cli

ALLOWED_CUTOUT_BACKEND = "ZhengPeng7/BiRefNet"
FORBIDDEN_CUTOUT_KEYWORDS = ("rmbg-2.0", "rmbg_2", "briaai/rmbg")


class EditWorker(BaseWorker):
    pool_name = "edit"
    default_model_id = "qwen-image-edit"
    worker_label = "edit"

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.birefnet: Any = None
        self.edit_pipe: Any = None
        self.birefnet_dir = Path(os.getenv("VF_BIREFNET_DIR") or (self.settings.models_dir / "BiRefNet"))

    def load_model(self) -> None:
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required in real GPU mode (use --dry-run on non-GPU hosts).")

        # Verify BiRefNet path does not point to forbidden non-commercial RMBG weights.
        biref_str = str(self.birefnet_dir).lower()
        for bad in FORBIDDEN_CUTOUT_KEYWORDS:
            if bad in biref_str:
                raise RuntimeError(f"Compliance violation: forbidden cutout model path '{self.birefnet_dir}'")

        from transformers import AutoModelForImageSegmentation  # type: ignore

        self.birefnet = AutoModelForImageSegmentation.from_pretrained(
            str(self.birefnet_dir),
            trust_remote_code=True,
            torch_dtype=torch.float32,
        ).to("cuda")
        self.birefnet.eval()

        # Load Qwen-Image-Edit via diffusers (BF16 resident).
        from diffusers import DiffusionPipeline  # type: ignore

        self.edit_pipe = DiffusionPipeline.from_pretrained(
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
        cutout_model = str(params.get("cutout_model") or ALLOWED_CUTOUT_BACKEND)
        for bad in FORBIDDEN_CUTOUT_KEYWORDS:
            if bad in cutout_model.lower():
                raise ValueError(
                    f"Compliance red line: '{cutout_model}' is non-commercial. Use '{ALLOWED_CUTOUT_BACKEND}'."
                )

        width = int(params.get("width", 1024))
        height = int(params.get("height", 1024))
        if width < 256 or height < 256 or width % 8 != 0 or height % 8 != 0:
            raise ValueError(f"width/height must be >= 256 and divisible by 8 (got {width}x{height})")

        steps = int(params.get("steps", 28))
        cfg = float(params.get("cfg", 4.0))
        strength = float(params.get("strength", 0.75))
        feather_px = int(params.get("feather_px", 4))
        enable_cutout = bool(params.get("enable_cutout", True))

        if not input_paths and not self.dry_run:
            raise ValueError("edit worker requires at least 1 input product image.")
        if not (0.0 < strength <= 1.0):
            raise ValueError(f"strength must be in (0, 1], got {strength}")

        return {
            "cutout_model": ALLOWED_CUTOUT_BACKEND,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "strength": strength,
            "feather_px": feather_px,
            "enable_cutout": enable_cutout,
        }

    def _run_birefnet_cutout(self, image: Image.Image, feather_px: int) -> Image.Image:
        torch = _try_import_torch()
        from PIL import ImageFilter
        from torchvision import transforms  # type: ignore

        orig_size = image.size
        tfm = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        # Note: torchvision deform_conv2d does not implement BFloat16 deformable_im2col on ZW810E.
        # Keep BiRefNet (~425MB) in FP32 for exact, crash-free matting.
        tensor = tfm(image.convert("RGB")).unsqueeze(0).to("cuda", dtype=torch.float32)
        with torch.inference_mode():
            preds = self.birefnet(tensor)[-1].sigmoid().cpu().float()
        mask = transforms.ToPILImage()(preds[0].squeeze()).resize(orig_size, Image.Resampling.BILINEAR)
        if feather_px > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=feather_px))
        rgba = image.convert("RGBA")
        rgba.putalpha(mask)
        return rgba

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
        out_path = work_dir / "edited.png"
        cutout_path = work_dir / "cutout.png"

        if self.dry_run:
            img = Image.new("RGB", (params["width"], params["height"]), (30, 41, 59))
            draw = ImageDraw.Draw(img)
            draw.text((24, 24), f"[DRY-RUN EDIT] seed={seed}\n{prompt[:60]}", fill=(226, 232, 240))
            img.save(out_path, format="PNG")
            img.save(cutout_path, format="PNG")
            return InferenceResult(
                output_path=out_path,
                output_ext="png",
                extra_files={"cutout": (cutout_path, "png")},
                extra_metadata={"cutout_model": ALLOWED_CUTOUT_BACKEND},
            )

        torch = _try_import_torch()
        src_img = Image.open(input_paths[0]).convert("RGB")
        working_img: Image.Image = src_img
        extra_files: Dict[str, tuple[Path, str]] = {}

        if params["enable_cutout"]:
            rgba = self._run_birefnet_cutout(src_img, params["feather_px"])
            rgba.save(cutout_path, format="PNG")
            extra_files["cutout"] = (cutout_path, "png")
            # Composite onto neutral studio gray as edit conditioning input.
            bg = Image.new("RGB", rgba.size, (235, 238, 242))
            bg.paste(rgba, mask=rgba.split()[-1])
            working_img = bg

        generator = torch.Generator(device="cuda").manual_seed(seed)
        call_kwargs: Dict[str, Any] = {
            "image": working_img,
            "prompt": prompt,
            "num_inference_steps": params["steps"],
            "width": params["width"],
            "height": params["height"],
            "generator": generator,
        }
        if negative_prompt:
            call_kwargs["negative_prompt"] = negative_prompt
            call_kwargs["true_cfg_scale"] = params["cfg"]
        out = self.edit_pipe(**call_kwargs)
        result_img = out.images[0]
        result_img.save(out_path, format="PNG")
        return InferenceResult(
            output_path=out_path,
            output_ext="png",
            extra_files=extra_files,
            extra_metadata={"cutout_model": ALLOWED_CUTOUT_BACKEND},
        )


def main() -> int:
    return run_worker_cli(
        EditWorker,
        description="edit_pool worker: BiRefNet (MIT) cutout + Qwen-Image-Edit relighting",
        default_prompt="Studio shot of smart door lock, soft key light from top-left, subtle contact shadow",
    )


if __name__ == "__main__":
    raise SystemExit(main())
