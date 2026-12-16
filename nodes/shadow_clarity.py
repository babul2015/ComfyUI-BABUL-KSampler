"""BABUL Shadow & Clarity ComfyUI V3 node."""

# SPDX-License-Identifier: MIT

from typing import Any, Optional, Union

import torch
import torch.nn.functional as F

from comfy_api.latest import io

from .common import (
    CATEGORY_IMAGE,
    _EPS,
    _HIGHLIGHT_KNEE,
    _REC709_B,
    _REC709_G,
    _REC709_R,
    _linear_to_srgb,
    _prepare_image_mask,
    _soft_shoulder,
    _srgb_to_linear,
    _validate_exec_ranges,
    _validate_widget_ranges,
    log,
)

_SC_GAMMA = 2.2
_SC_Y_EPS = 1e-7
_SC_Y_OUT_MAX = 1.50
_SC_RATIO_Y_MIN = 1e-5
_SC_RATIO_GAIN_MAX = 4.0
_SC_MACRO_RADIUS_FRAC = 0.035
_SC_MACRO_RADIUS_MIN = 2
_SC_MACRO_RADIUS_MAX = 64
_SC_MICRO_RADIUS_FRAC = 0.008
_SC_MICRO_RADIUS_MIN = 1
_SC_MICRO_RADIUS_MAX = 14
_SC_GUIDED_EPS_MACRO = 0.012
_SC_GUIDED_EPS_MICRO = 0.004
_SC_DENOISE_POW = 1.6
_SC_SHADOW_LIFT_GAIN = 1.35
_SC_SHADOW_HIGH_POW = 2.2
_SC_SHADOW_LOW_POW = 0.55
_SC_HL_PULL_GAIN = 0.28
_SC_HL_PULL_POW = 2.2
_SC_HL_PULL_TAPER = 0.35
_SC_HL_PUSH_GAIN = 0.25
_SC_HL_PUSH_POW = 1.8
_SC_HL_PUSH_SOFT_POW = 0.75
_SC_CLARITY_GAIN = 0.65
_SC_DETAIL_GAIN = 0.65
_SC_DETAIL_GATE_MIN = 0.06
_SC_DETAIL_GATE_SPAN = 0.14
_SC_CHROMA_COMP_GAIN = 0.18
_SC_CHROMA_COMP_POW = 1.5
_SC_PEAK_CLARITY_MARGIN = 0.75
_SC_PEAK_DETAIL_MARGIN = 0.50
_SC_PEAK_SHADOW_MARGIN = 0.75
_SC_PEAK_HIGHLIGHT_MARGIN = 0.30


class BabulShadowClarity(io.ComfyNode):
    """Pure mathematical backlit shadow recovery, highlights, halo-free clarity, and denoise node."""

    _PARAM_RANGES = (
        ("shadow_recovery", 0.0, 1.0),
        ("highlights", -1.0, 1.0),
        ("clarity", -0.5, 1.0),
        ("detail_enhance", 0.0, 1.0),
        ("shadow_denoise", 0.0, 1.0),
        ("highlight_protection", 0.0, 1.0),
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL Shadow & Clarity."""
        return io.Schema(
            node_id="BabulShadowClarity",
            display_name="BABUL Shadow & Clarity",
            category=CATEGORY_IMAGE,
            description=(
                "Pure mathematical backlit shadow recovery, active highlights control, halo-free "
                "Guided Filter clarity (dehaze), shadow noise suppression, and micro-detail "
                "enhancement in IMAGE space—no .pth model required."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Float.Input(
                    "shadow_recovery", default=0.45, min=0.00, max=1.00, step=0.05,
                    tooltip=(
                        "Asymmetric backlit shadow lift; anchors pure blacks and bright skies "
                        "while lifting dark subjects (0 = off)."
                    ),
                ),
                io.Float.Input(
                    "highlights", default=0.00, min=-1.00, max=1.00, step=0.05,
                    tooltip=(
                        "Photographer's active highlights control: negative values recover/darken "
                        "bright skies & windows, positive values boost bright highlights (0 = off)."
                    ),
                ),
                io.Float.Input(
                    "clarity", default=0.35, min=-0.50, max=1.00, step=0.05,
                    tooltip="Halo-free Guided Filter local contrast / dehaze pop (0 = off).",
                ),
                io.Float.Input(
                    "detail_enhance", default=0.20, min=0.00, max=1.00, step=0.05,
                    tooltip="Micro-detail sharpness gated away from flat noisy shadows (0 = off).",
                ),
                io.Float.Input(
                    "shadow_denoise", default=0.20, min=0.00, max=1.00, step=0.05,
                    tooltip=(
                        "Edge-preserving smoothing in dark low-variance regions before "
                        "shadow lifting (0 = off)."
                    ),
                ),
                io.Float.Input(
                    "highlight_protection", default=0.85, min=0.00, max=1.00, step=0.05,
                    tooltip=(
                        "Clipping guard above 0.85 linear RGB: rolls clarity/detail overshoots "
                        "smoothly into [0, 1] instead of hard-clipping flat white (0 = hard clip)."
                    ),
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip=(
                        "Optional mask to apply shadow & clarity selectively "
                        "(white=1.0 affected, black=0.0 preserved)."
                    ),
                ),
                io.Boolean.Input(
                    "invert_mask", default=False, optional=True,
                    tooltip="Invert the connected mask (shown only while a mask is connected).",
                ),
                io.Boolean.Input(
                    "bypass", default=False, optional=True,
                    tooltip=(
                        "Internal node bypass: passes the input image through unchanged "
                        "without turning the node transparent pink."
                    ),
                ),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def validate_inputs(cls, **kwargs: Any) -> Union[bool, str]:
        """Validate numeric ranges before queuing."""
        return _validate_widget_ranges(cls._PARAM_RANGES, kwargs)

    @staticmethod
    def _box_filter(x: torch.Tensor, radius: int) -> torch.Tensor:
        if x.shape[-2] <= 1 or x.shape[-1] <= 1:
            return x
        r = max(1, min(radius, x.shape[-2] - 1, x.shape[-1] - 1))
        k = 2 * r + 1
        padded = F.pad(x, (r, r, r, r), mode="reflect")
        horizontal = F.avg_pool2d(padded, kernel_size=(1, k), stride=1)
        return F.avg_pool2d(horizontal, kernel_size=(k, 1), stride=1)

    @classmethod
    def _guided_filter(cls, guide: torch.Tensor, radius: int, eps: float) -> torch.Tensor:
        mean_i = cls._box_filter(guide, radius)
        mean_ii = cls._box_filter(guide * guide, radius)
        var_i = (mean_ii - mean_i * mean_i).clamp(min=0.0)
        a = var_i / (var_i + eps)
        b = mean_i - a * mean_i
        mean_a = cls._box_filter(a, radius)
        mean_b = cls._box_filter(b, radius)
        return (mean_a * guide + mean_b).clamp(0.0, 1.0)

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        shadow_recovery: float,
        highlights: float,
        clarity: float,
        detail_enhance: float,
        shadow_denoise: float,
        highlight_protection: float,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
        bypass: bool = False,
    ) -> io.NodeOutput:
        """Apply Guided Filter shadow recovery, active highlights, clarity, and micro-detail."""
        if bypass:
            return io.NodeOutput(image)

        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] == 0 or image.shape[-1] < 3:
            raise ValueError(
                "BABUL Shadow & Clarity: 'image' must be a non-empty [B, H, W, C] tensor with C >= 3."
            )
        _validate_exec_ranges(
            cls._PARAM_RANGES,
            {
                "shadow_recovery": shadow_recovery,
                "highlights": highlights,
                "clarity": clarity,
                "detail_enhance": detail_enhance,
                "shadow_denoise": shadow_denoise,
                "highlight_protection": highlight_protection,
            },
            "BABUL Shadow & Clarity",
        )

        if (
            abs(shadow_recovery) < _EPS
            and abs(highlights) < _EPS
            and abs(clarity) < _EPS
            and abs(detail_enhance) < _EPS
            and abs(shadow_denoise) < _EPS
        ):
            return io.NodeOutput(image)

        orig_dtype = image.dtype
        with torch.inference_mode():
            img = image if image.dtype == torch.float32 else image.float()
            if not torch.isfinite(img).all():
                log.warning(
                    "Non-finite values detected in BABUL Shadow & Clarity input; "
                    "returning input image."
                )
                return io.NodeOutput(image)

            has_alpha = img.shape[-1] > 3
            lin_orig = _srgb_to_linear(img[..., :3])

            h, w = img.shape[1], img.shape[2]
            min_dim = max(2, min(h, w))
            r_macro = max(
                _SC_MACRO_RADIUS_MIN,
                min(_SC_MACRO_RADIUS_MAX, int(round(min_dim * _SC_MACRO_RADIUS_FRAC))),
            )
            r_micro = max(
                _SC_MICRO_RADIUS_MIN,
                min(_SC_MICRO_RADIUS_MAX, int(round(min_dim * _SC_MICRO_RADIUS_FRAC))),
            )

            y_lin = (
                _REC709_R * lin_orig[..., 0:1]
                + _REC709_G * lin_orig[..., 1:2]
                + _REC709_B * lin_orig[..., 2:3]
            ).clamp(min=0.0)
            y_perc = torch.pow(y_lin.clamp(min=_SC_Y_EPS), 1.0 / _SC_GAMMA).permute(0, 3, 1, 2)

            base_micro = cls._guided_filter(y_perc, r_micro, eps=_SC_GUIDED_EPS_MICRO)
            y_clean = y_perc
            if shadow_denoise > _EPS:
                w_dn = shadow_denoise * ((1.0 - y_perc).clamp(0.0, 1.0) ** _SC_DENOISE_POW)
                y_clean = y_perc * (1.0 - w_dn) + base_micro * w_dn

            base_macro = cls._guided_filter(y_clean, r_macro, eps=_SC_GUIDED_EPS_MACRO)
            d_macro = y_clean - base_macro
            d_micro = y_clean - base_micro

            lift = 0.0
            if shadow_recovery > _EPS:
                alpha = shadow_recovery * _SC_SHADOW_LIFT_GAIN
                lift = (
                    alpha
                    * ((1.0 - base_macro).clamp(0.0, 1.0) ** _SC_SHADOW_HIGH_POW)
                    * (base_macro.clamp(min=_SC_Y_EPS) ** _SC_SHADOW_LOW_POW)
                )

            hl_delta = 0.0
            if highlights < -_EPS:
                pull = -highlights
                hl_delta = -(
                    pull
                    * _SC_HL_PULL_GAIN
                    * (base_macro ** _SC_HL_PULL_POW)
                    * (1.0 - _SC_HL_PULL_TAPER * base_macro)
                )
            elif highlights > _EPS:
                push = highlights
                hl_delta = (
                    push
                    * _SC_HL_PUSH_GAIN
                    * (base_macro ** _SC_HL_PUSH_POW)
                    * ((1.0 - base_macro).clamp(0.0, 1.0) ** _SC_HL_PUSH_SOFT_POW)
                )

            base_out = (base_macro + lift + hl_delta).clamp(0.0, 1.0)

            y_out = base_out + (1.0 + clarity * _SC_CLARITY_GAIN) * d_macro
            if detail_enhance > _EPS:
                detail_gate = torch.clamp(
                    (y_clean - _SC_DETAIL_GATE_MIN) / _SC_DETAIL_GATE_SPAN, 0.0, 1.0
                )
                y_out = y_out + (detail_enhance * _SC_DETAIL_GAIN) * detail_gate * d_micro

            y_out = y_out.clamp(0.0, _SC_Y_OUT_MAX).permute(0, 2, 3, 1)
            y_lin_out = torch.pow(y_out, _SC_GAMMA)

            gain_y = torch.clamp(
                y_lin_out / y_lin.clamp(min=_SC_RATIO_Y_MIN), min=0.0, max=_SC_RATIO_GAIN_MAX
            )
            lin_out = lin_orig * gain_y

            if shadow_recovery > _EPS:
                y_actual = y_lin * gain_y
                lift_mask = (
                    (1.0 - base_macro.permute(0, 2, 3, 1)).clamp(0.0, 1.0) ** _SC_CHROMA_COMP_POW
                )
                sat_comp = 1.0 + _SC_CHROMA_COMP_GAIN * shadow_recovery * lift_mask
                lin_out = (y_actual + (lin_out - y_actual) * sat_comp).clamp(min=0.0)

            hard = lin_out.clamp(0.0, 1.0)
            if highlight_protection > _EPS:
                peak = (
                    1.0
                    + max(0.0, clarity) * _SC_PEAK_CLARITY_MARGIN
                    + detail_enhance * _SC_PEAK_DETAIL_MARGIN
                    + shadow_recovery * _SC_PEAK_SHADOW_MARGIN
                    + max(0.0, highlights) * _SC_PEAK_HIGHLIGHT_MARGIN
                )
                soft = _soft_shoulder(lin_out, _HIGHLIGHT_KNEE, peak).clamp(0.0, 1.0)
                lin_out = (1.0 - highlight_protection) * hard + highlight_protection * soft
            else:
                lin_out = hard

            m = _prepare_image_mask(
                mask, img.shape[0], img.shape[1], img.shape[2],
                bool(invert_mask), img.device, "BABUL Shadow & Clarity",
            )
            if m is not None:
                lin_out = lin_out * m + lin_orig * (1.0 - m)

            srgb_out = torch.clamp(_linear_to_srgb(lin_out), 0.0, 1.0)
            if has_alpha:
                srgb_out = torch.cat([srgb_out, img[..., 3:]], dim=-1)

            if not torch.isfinite(srgb_out).all():
                log.warning(
                    "Non-finite values detected in BABUL Shadow & Clarity output; "
                    "returning input image."
                )
                return io.NodeOutput(image)

            out = srgb_out if srgb_out.dtype == orig_dtype else srgb_out.to(dtype=orig_dtype)
            return io.NodeOutput(out)