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

from PIL import Image, ImageDraw, ImageFilter

from .base_worker import BaseWorker, InferenceResult, _try_import_torch, run_worker_cli

ALLOWED_CUTOUT_BACKEND = "ZhengPeng7/BiRefNet"
FORBIDDEN_CUTOUT_KEYWORDS = ("rmbg-2.0", "rmbg_2", "briaai/rmbg")


def _adaptive_feather_radius(size: tuple[int, int], requested: int) -> int:
    """Scale feather radius proportionally so small inputs are never blurred soft."""
    if requested <= 0:
        return 0
    min_dim = min(size)
    # 1024px -> up to requested (capped sensibly); 150px -> 1px crisp edge.
    return max(1, min(requested, max(1, int(round(min_dim / 350.0)))))


def _extract_tight_rgba(rgba: Image.Image, *, alpha_threshold: int = 16, pad_ratio: float = 0.02) -> Image.Image:
    """Crop RGBA cutout tightly around non-transparent subject pixels."""
    alpha = rgba.split()[-1]
    bbox = alpha.point(lambda a: 255 if a > alpha_threshold else 0).getbbox()
    if bbox is None:
        return rgba
    x0, y0, x1, y1 = bbox
    pad = max(2, int(round(max(x1 - x0, y1 - y0) * pad_ratio)))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(rgba.width, x1 + pad)
    y1 = min(rgba.height, y1 + pad)
    return rgba.crop((x0, y0, x1, y1))


def _place_subject_on_canvas(
    rgba: Image.Image,
    *,
    canvas_w: int,
    canvas_h: int,
    max_width_ratio: float = 0.62,
    max_height_ratio: float = 0.56,
    anchor_y_ratio: float = 0.58,
    bg_rgb: tuple[int, int, int] = (235, 238, 242),
) -> tuple[Image.Image, Image.Image]:
    """Place the cutout subject proportionally on target canvas.

    Returns (placed_rgba_transparent, working_rgb_on_neutral_bg).
    """
    tight = _extract_tight_rgba(rgba)
    target_w = max(1, int(round(canvas_w * max_width_ratio)))
    target_h = max(1, int(round(canvas_h * max_height_ratio)))
    scale = min(target_w / max(tight.width, 1), target_h / max(tight.height, 1))
    new_w = max(1, int(round(tight.width * scale)))
    new_h = max(1, int(round(tight.height * scale)))
    resized = tight.resize((new_w, new_h), Image.Resampling.LANCZOS)

    pos_x = (canvas_w - new_w) // 2
    # Slightly lower center leaves clean headroom for commercial overlays & natural shadow floor.
    center_y = int(round(canvas_h * anchor_y_ratio))
    pos_y = max(0, min(canvas_h - new_h, center_y - new_h // 2))

    placed_rgba = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    placed_rgba.paste(resized, (pos_x, pos_y), mask=resized.split()[-1])

    working_rgb = Image.new("RGB", (canvas_w, canvas_h), bg_rgb)
    working_rgb.paste(resized, (pos_x, pos_y), mask=resized.split()[-1])
    return placed_rgba, working_rgb


def _composite_preserved_subject(
    generated_bg: Image.Image,
    placed_rgba: Image.Image,
    *,
    edge_feather_px: int = 1,
    ambient_tint_strength: float = 0.08,
) -> Image.Image:
    """Lock original product pixels back onto the generated studio scene.

    Preserves geometry, stems, engraved markings, logos, and packaging text 100%
    pixel-identically inside the subject core, while blending a thin feathered edge
    and optional subtle ambient color cast so the product does not look pasted on.
    """
    import numpy as np  # type: ignore

    bg = generated_bg.convert("RGB")
    if bg.size != placed_rgba.size:
        bg = bg.resize(placed_rgba.size, Image.Resampling.LANCZOS)

    fg_rgb = np.asarray(placed_rgba.convert("RGB"), dtype=np.float32)
    alpha_img = placed_rgba.split()[-1]
    alpha_raw = np.asarray(alpha_img, dtype=np.float32) / 255.0

    # Subtle ambient color harmony strictly limited to outer luminance/tint (keeps product faithful).
    if ambient_tint_strength > 0.0:
        bg_arr = np.asarray(bg, dtype=np.float32)
        bg_mean = bg_arr.mean(axis=(0, 1), keepdims=True)
        fg_mask = alpha_raw > 0.5
        if np.any(fg_mask):
            fg_mean = fg_rgb[fg_mask].mean(axis=0, keepdims=True)
            # Small bounded gain per channel to avoid strong color shift on branded goods.
            gain = np.clip(bg_mean / np.maximum(fg_mean, 1.0), 0.90, 1.10)
            blended_gain = 1.0 + (gain - 1.0) * float(min(max(ambient_tint_strength, 0.0), 0.25))
            # Apply only weakly near the rim via dilated/eroded boundary mask, leaving core untouched.
            eroded = np.asarray(alpha_img.filter(ImageFilter.MinFilter(5)), dtype=np.float32) / 255.0
            rim = np.clip(alpha_raw - eroded, 0.0, 1.0)[..., None]
            fg_rgb = np.clip(fg_rgb * (1.0 + (blended_gain - 1.0) * rim), 0.0, 255.0)

    comp_alpha = alpha_img
    if edge_feather_px > 0:
        # Feather strictly on the outer boundary while keeping the opaque core 100% solid.
        soft = alpha_img.filter(ImageFilter.GaussianBlur(radius=edge_feather_px))
        eroded_core = alpha_img.filter(ImageFilter.MinFilter(max(3, edge_feather_px * 2 + 1)))
        soft_arr = np.asarray(soft, dtype=np.float32)
        core_arr = np.asarray(eroded_core, dtype=np.float32)
        merged_a = np.where(core_arr > 200, 255.0, soft_arr)
        comp_alpha = Image.fromarray(np.clip(merged_a, 0, 255).astype(np.uint8), mode="L")

    fg_img = Image.fromarray(np.clip(fg_rgb, 0, 255).astype(np.uint8), mode="RGB")
    out = bg.copy()
    out.paste(fg_img, (0, 0), mask=comp_alpha)
    return out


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

        steps = int(params.get("steps", 20))
        cfg = float(params.get("cfg", 4.0))
        feather_px = int(params.get("feather_px", 2))
        enable_cutout = bool(params.get("enable_cutout", True))
        preserve_subject = bool(params.get("preserve_subject", True))
        subject_width_ratio = float(params.get("subject_width_ratio", 0.62))
        subject_height_ratio = float(params.get("subject_height_ratio", 0.56))
        subject_anchor_y = float(params.get("subject_anchor_y", 0.58))
        edge_feather_px = int(params.get("edge_feather_px", 1))
        ambient_tint_strength = float(params.get("ambient_tint_strength", 0.08))

        if not input_paths and not self.dry_run:
            raise ValueError("edit worker requires at least 1 input product image.")
        if not (0.15 <= subject_width_ratio <= 0.95):
            raise ValueError(f"subject_width_ratio must be in [0.15, 0.95], got {subject_width_ratio}")
        if not (0.15 <= subject_height_ratio <= 0.95):
            raise ValueError(f"subject_height_ratio must be in [0.15, 0.95], got {subject_height_ratio}")
        if not (0.1 <= subject_anchor_y <= 0.9):
            raise ValueError(f"subject_anchor_y must be in [0.1, 0.9], got {subject_anchor_y}")

        return {
            "cutout_model": ALLOWED_CUTOUT_BACKEND,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "feather_px": feather_px,
            "enable_cutout": enable_cutout,
            "preserve_subject": preserve_subject,
            "subject_width_ratio": subject_width_ratio,
            "subject_height_ratio": subject_height_ratio,
            "subject_anchor_y": subject_anchor_y,
            "edge_feather_px": edge_feather_px,
            "ambient_tint_strength": ambient_tint_strength,
        }

    def _run_birefnet_cutout(self, image: Image.Image, feather_px: int) -> Image.Image:
        torch = _try_import_torch()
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
        eff_feather = _adaptive_feather_radius(orig_size, feather_px)
        if eff_feather > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=eff_feather))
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
                extra_metadata={
                    "cutout_model": ALLOWED_CUTOUT_BACKEND,
                    "preserve_subject": params["preserve_subject"],
                },
            )

        torch = _try_import_torch()
        src_img = Image.open(input_paths[0]).convert("RGB")
        working_img: Image.Image = src_img
        placed_rgba: Image.Image | None = None
        extra_files: Dict[str, tuple[Path, str]] = {}

        if params["enable_cutout"]:
            rgba = self._run_birefnet_cutout(src_img, params["feather_px"])
            rgba.save(cutout_path, format="PNG")
            extra_files["cutout"] = (cutout_path, "png")
            # Pre-compose onto target aspect canvas so the edit model never has to guess layout/scale.
            placed_rgba, working_img = _place_subject_on_canvas(
                rgba,
                canvas_w=params["width"],
                canvas_h=params["height"],
                max_width_ratio=params["subject_width_ratio"],
                max_height_ratio=params["subject_height_ratio"],
                anchor_y_ratio=params["subject_anchor_y"],
            )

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

        if params["preserve_subject"] and placed_rgba is not None:
            result_img = _composite_preserved_subject(
                result_img,
                placed_rgba,
                edge_feather_px=params["edge_feather_px"],
                ambient_tint_strength=params["ambient_tint_strength"],
            )

        result_img.save(out_path, format="PNG")
        return InferenceResult(
            output_path=out_path,
            output_ext="png",
            extra_files=extra_files,
            extra_metadata={
                "cutout_model": ALLOWED_CUTOUT_BACKEND,
                "preserve_subject": params["preserve_subject"],
            },
        )


def main() -> int:
    return run_worker_cli(
        EditWorker,
        description="edit_pool worker: BiRefNet (MIT) cutout + Qwen-Image-Edit relighting",
        default_prompt="Studio shot of smart door lock, soft key light from top-left, subtle contact shadow",
    )


if __name__ == "__main__":
    raise SystemExit(main())
