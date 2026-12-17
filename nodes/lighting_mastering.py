"""BABUL Lighting Mastering ComfyUI V3 node: pixel-space L(LAB) Self-Multiply & Shadow Lift."""

# SPDX-License-Identifier: MIT

from typing import Any, Optional, Union

import torch

from comfy_api.latest import io

from .common import (
    CATEGORY_IMAGE,
    _EPS,
    _TONAL_MASK_MODES,
    _apply_lighting_mastering,
    _build_tonal_masks,
    _prepare_image_mask,
    _validate_exec_ranges,
    _validate_widget_ranges,
    log,
)


class BabulLightingMastering(io.ComfyNode):
    """Pixel-space L(LAB)-masked Self-Multiply & adaptive Shadow Lift for any IMAGE plate."""

    _PARAM_RANGES = (
        ("tonal_density", 0.00, 1.00),
        ("chroma_lock", 0.00, 1.00),
        ("shadow_lift", 0.00, 2.00),
        ("clip_threshold", 0.90, 1.05),
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL Lighting Mastering."""
        return io.Schema(
            node_id="BabulLightingMastering",
            display_name="BABUL Lighting Mastering",
            category=CATEGORY_IMAGE,
            description=(
                "Applies L(LAB)-masked Self-Multiply tonal density and adaptive shadow lift "
                "directly in IMAGE space (for Load Image, VAEDecodeTiled, upscaled plates, or "
                "external decoders) and outputs the L(LAB) luminosity or clip mask."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Float.Input(
                    "tonal_density",
                    default=0.50,
                    min=0.00,
                    max=1.00,
                    step=0.05,
                    tooltip=(
                        "L(LAB)-masked Self-Multiply density (0.50 = 50% multiply gated by "
                        "L(LAB) luminosity mask, 0.00 = off)."
                    ),
                ),
                io.Float.Input(
                    "chroma_lock",
                    default=0.00,
                    min=0.00,
                    max=1.00,
                    step=0.05,
                    tooltip=(
                        "0.00 = standard RGB Self-Multiply; higher values preserve original "
                        "linear chroma ratios during density compression."
                    ),
                ),
                io.Float.Input(
                    "shadow_lift",
                    default=0.30,
                    min=0.00,
                    max=2.00,
                    step=0.05,
                    tooltip=(
                        "Adaptive shadow brightness lift gated by L(LAB) mask (0.30 = 1.30x "
                        "shadow brightness factor; 0.00 = off)."
                    ),
                ),
                io.Combo.Input(
                    "mask_mode",
                    options=list(_TONAL_MASK_MODES),
                    default="luminosity_lab_norm",
                    tooltip=(
                        "luminosity_lab_norm: tail-normalized CIE L* [0,1] (matches ImageToMask); "
                        "luminosity_lab: raw CIE L* (also used as mastering gate); "
                        "luminosity_inverted: 1 - normalized L*; highlight_clip: >= clip_threshold."
                    ),
                ),
                io.Float.Input(
                    "clip_threshold",
                    default=0.95,
                    min=0.90,
                    max=1.05,
                    step=0.005,
                    tooltip="Threshold used when mask_mode is set to highlight_clip.",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip=(
                        "Optional mask to apply lighting mastering selectively "
                        "(white=1.0 affected, black=0.0 preserved)."
                    ),
                ),
                io.Boolean.Input(
                    "invert_mask",
                    default=False,
                    optional=True,
                    tooltip="Invert the connected mask (shown only while a mask is connected).",
                ),
                io.Boolean.Input(
                    "bypass",
                    default=False,
                    optional=True,
                    tooltip=(
                        "Internal node bypass: passes the input image through unchanged "
                        "without turning the node transparent pink."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE"),
                io.Mask.Output(display_name="LUMINOSITY_MASK"),
            ],
        )

    @classmethod
    def validate_inputs(cls, **kwargs: Any) -> Union[bool, str]:
        """Validate numeric and combo inputs before queuing."""
        if "mask_mode" in kwargs and kwargs["mask_mode"] not in _TONAL_MASK_MODES:
            return f"Invalid mask_mode: {kwargs['mask_mode']}"
        return _validate_widget_ranges(cls._PARAM_RANGES, kwargs)

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        tonal_density: float = 0.50,
        chroma_lock: float = 0.00,
        shadow_lift: float = 0.30,
        mask_mode: str = "luminosity_lab_norm",
        clip_threshold: float = 0.95,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
        bypass: bool = False,
    ) -> io.NodeOutput:
        """Apply L(LAB)-masked Self-Multiply and adaptive shadow lift to an IMAGE tensor."""
        if (
            not torch.is_tensor(image)
            or image.ndim != 4
            or image.shape[0] == 0
            or image.shape[1] == 0
            or image.shape[2] == 0
            or image.shape[-1] < 3
        ):
            raise ValueError(
                "BABUL Lighting Mastering: 'image' must be a non-empty [B, H, W, C] tensor "
                "with C >= 3."
            )
        if mask_mode not in _TONAL_MASK_MODES:
            raise ValueError(
                f"BABUL Lighting Mastering: unknown mask_mode {mask_mode!r}."
            )

        _validate_exec_ranges(
            cls._PARAM_RANGES,
            {
                "tonal_density": tonal_density,
                "chroma_lock": chroma_lock,
                "shadow_lift": shadow_lift,
                "clip_threshold": clip_threshold,
            },
            "BABUL Lighting Mastering",
        )

        orig_dtype = image.dtype
        with torch.inference_mode():
            img = image if image.dtype == torch.float32 else image.float()
            if not torch.isfinite(img).all():
                log.warning(
                    "Non-finite values detected in BABUL Lighting Mastering input; "
                    "returning input image."
                )
                return io.NodeOutput(
                    image,
                    torch.zeros(image.shape[:3], dtype=torch.float32, device=image.device),
                )

            has_alpha = img.shape[-1] > 3
            rgb_raw = img[..., :3]
            srgb_orig = rgb_raw.clamp(0.0, 1.0)
            gate_mask, out_mask = _build_tonal_masks(
                srgb_orig, mask_mode, clip_threshold, raw_rgb=rgb_raw
            )
            out_mask = out_mask.contiguous()

            if bypass or (tonal_density <= _EPS and shadow_lift <= _EPS):
                return io.NodeOutput(image, out_mask)

            srgb_out = _apply_lighting_mastering(
                srgb_orig,
                gate_mask,
                tonal_density=tonal_density,
                chroma_lock=chroma_lock,
                shadow_lift=shadow_lift,
            )

            m = _prepare_image_mask(
                mask, img.shape[0], img.shape[1], img.shape[2],
                bool(invert_mask), img.device, "BABUL Lighting Mastering",
            )
            if m is not None:
                srgb_out = torch.lerp(srgb_orig, srgb_out, m)
            del m

            if has_alpha:
                srgb_out = torch.cat([srgb_out, img[..., 3:]], dim=-1)

            if not torch.isfinite(srgb_out).all():
                log.warning(
                    "Non-finite values detected in BABUL Lighting Mastering output; "
                    "returning input image."
                )
                return io.NodeOutput(image, out_mask)

            out = srgb_out if srgb_out.dtype == orig_dtype else srgb_out.to(dtype=orig_dtype)
            return io.NodeOutput(out, out_mask)