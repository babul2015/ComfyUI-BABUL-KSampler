"""BABUL White Balance ComfyUI V3 node."""

# SPDX-License-Identifier: MIT

import math
from typing import Any, Optional, Union

import torch

from comfy_api.latest import io

from .common import (
    CATEGORY_IMAGE,
    _EPS,
    _HIGHLIGHT_KNEE,
    _MAX_WB_CACHE,
    _NORM_EPS,
    _OKLAB_MATRIX_CACHE,
    _REC709_B,
    _REC709_G,
    _REC709_R,
    _SIGMA_EPS,
    _STD_EPS,
    _WB_MATRIX_CACHE,
    _linear_to_srgb,
    _lru_get,
    _lru_put,
    _prepare_image_mask,
    _soft_shoulder,
    _srgb_to_linear,
    _validate_exec_ranges,
    _validate_widget_ranges,
    log,
)

_CCT_MIN = 1667.0
_CCT_MAX = 25000.0
_WB_REF_CCT = 6500.0
_WB_DST_CCT_MIN = 2000.0
_WB_DST_CCT_MAX = 24000.0
_WB_MIRED_WARM_SLOPE = 1.10
_WB_MIRED_COOL_SLOPE = 0.85
_WB_TINT_DUV_MAX = 0.035
_WB_TINT_FINITE_DIFF_K = 50.0
_WB_LUM_RATIO_MIN = 0.50
_WB_LUM_RATIO_MAX = 2.00

_OKLAB_SAT_POS_GAIN = 0.85
_OKLAB_CHROMA_NORM_POS = 0.26
_OKLAB_CHROMA_POW = 1.40
_OKLAB_CHROMA_NORM_NEG = 0.28
_OKLAB_VIB_POS_GAIN = 1.15
_OKLAB_VIB_NEG_GAIN = 0.65
_OKLAB_SHADOW_MIN_L = 0.05
_OKLAB_SHADOW_SPAN_L = 0.12
_OKLAB_SKIN_HUE_RAD = 0.78
_OKLAB_SKIN_HUE_SIGMA = 0.40
_OKLAB_SKIN_C_MIN = 0.01
_OKLAB_SKIN_C_RISE = 0.03
_OKLAB_SKIN_C_MAX = 0.20
_OKLAB_SKIN_C_FALL = 0.07
_OKLAB_TOTAL_SCALE_MAX = 3.00


class BabulWhiteBalance(io.ComfyNode):
    """Bradford LMS white balance + perceptual OKLab vibrance and saturation node."""

    _D65_XY = (0.3127, 0.3290)
    _PARAM_RANGES = (
        ("temperature", -100.0, 100.0),
        ("tint", -100.0, 100.0),
        ("vibrance", -100.0, 100.0),
        ("saturation", -100.0, 100.0),
        ("skin_protection", 0.0, 1.0),
        ("preserve_luminance", 0.0, 1.0),
        ("highlight_protection", 0.0, 1.0),
    )

    _SRGB_TO_XYZ = (
        (0.4124564, 0.3575761, 0.1804375),
        (0.2126729, 0.7151522, 0.0721750),
        (0.0193339, 0.1191920, 0.9503041),
    )
    _BRADFORD = (
        (0.8951000, 0.2664000, -0.1614000),
        (-0.7502000, 1.7135000, 0.0367000),
        (0.0389000, -0.0685000, 1.0296000),
    )
    _LIN_TO_OKLMS = (
        (0.4122214708, 0.5363325363, 0.0514459929),
        (0.2119034982, 0.6806995451, 0.1073969566),
        (0.0883024619, 0.2817188376, 0.6299787005),
    )
    _OKLMS_TO_LIN = (
        (4.0767416621, -3.3077115913, 0.2309699292),
        (-1.2684380046, 2.6097574011, -0.3413193965),
        (-0.0041960863, -0.7034186147, 1.7076147010),
    )
    _OKLMS_TO_LAB = (
        (0.2104542553, 0.7936177850, -0.0040720468),
        (1.9779984951, -2.4285922050, 0.4505937099),
        (0.0259040371, 0.7827717662, -0.8086757660),
    )
    _LAB_TO_OKLMS = (
        (1.0000000000, 0.3963377774, 0.2158037573),
        (1.0000000000, -0.1055613458, -0.0638541728),
        (1.0000000000, -0.0894841775, -1.2914855480),
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL White Balance."""
        return io.Schema(
            node_id="BabulWhiteBalance",
            display_name="BABUL White Balance",
            category=CATEGORY_IMAGE,
            description=(
                "Bradford LMS white balance + perceptual OKLab vibrance & saturation with "
                "Gaussian skin-tone protection and chroma-compressing gamut mapping. "
                "Connect after VAE Decode."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Float.Input(
                    "temperature", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip=(
                        "Mired-linear color temperature relative to D65 "
                        "(-100 = cool blue daylight, +100 = warm golden tungsten, 0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "tint", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip="Perpendicular CIE 1960 Duv tint (-100 = green, +100 = magenta, 0 = neutral).",
                ),
                io.Float.Input(
                    "vibrance", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip=(
                        "OKLab low-chroma priority vibrance with shadow noise guard and "
                        "skin-tone protection (0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "saturation", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip=(
                        "Perceptual OKLab saturation with gamut mapping "
                        "(-100 = perceptual B&W, 0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "skin_protection", default=0.75, min=0.00, max=1.00, step=0.05,
                    tooltip=(
                        "Attenuates positive vibrance boost across natural human skin hues "
                        "in OKLab space."
                    ),
                ),
                io.Float.Input(
                    "preserve_luminance", default=0.75, min=0.00, max=1.00, step=0.05,
                    tooltip="Preserves original Rec.709 linear luminance during white balance adaptation.",
                ),
                io.Float.Input(
                    "highlight_protection", default=0.80, min=0.00, max=1.00, step=0.05,
                    tooltip=(
                        "Soft shoulder above 0.85 linear that rolls white-balance overshoot into "
                        "[0, 1] instead of hard-clipping (0 = hard clip; neutral white shifts "
                        "only when temperature/tint != 0)."
                    ),
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip=(
                        "Optional mask to apply color grading selectively "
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
    def _cct_to_xy(T: float) -> tuple[float, float]:
        T = max(_CCT_MIN, min(_CCT_MAX, T))
        if T <= 4000.0:
            x = -0.2661239e9 / (T ** 3) - 0.2343589e6 / (T ** 2) + 0.8776956e3 / T + 0.179910
        else:
            x = -3.0258469e9 / (T ** 3) + 2.1070379e6 / (T ** 2) + 0.2226347e3 / T + 0.240390

        if T <= 2222.0:
            y = -1.1063814 * (x ** 3) - 1.34811020 * (x ** 2) + 2.18555832 * x - 0.20219683
        elif T <= 4000.0:
            y = -0.9549476 * (x ** 3) - 1.37418593 * (x ** 2) + 2.09137015 * x - 0.16748867
        else:
            y = 3.0817580 * (x ** 3) - 5.87338670 * (x ** 2) + 3.75112997 * x - 0.37001483
        return x, y

    @staticmethod
    def _xy_to_uv(x: float, y: float) -> tuple[float, float]:
        denom = max(-2.0 * x + 12.0 * y + 3.0, _NORM_EPS)
        return (4.0 * x) / denom, (6.0 * y) / denom

    @staticmethod
    def _uv_to_xy(u: float, v: float) -> tuple[float, float]:
        denom = max(u - 4.0 * v + 2.0, _NORM_EPS)
        return (1.5 * u) / denom, v / denom

    @staticmethod
    def _xy_to_xyz(x: float, y: float) -> tuple[float, float, float]:
        y_safe = max(y, _SIGMA_EPS)
        return x / y_safe, 1.0, (1.0 - x - y_safe) / y_safe

    @classmethod
    def _build_bradford_matrix(
        cls, temperature: float, tint: float, device: torch.device
    ) -> torch.Tensor:
        cache_key = (round(float(temperature), 4), round(float(tint), 4), str(device))
        cached = _lru_get(_WB_MATRIX_CACHE, cache_key)
        if cached is not None:
            return cached

        t_ref = _WB_REF_CCT
        mired_shift = temperature * (
            _WB_MIRED_WARM_SLOPE if temperature >= 0.0 else _WB_MIRED_COOL_SLOPE
        )
        t_dst = max(
            _WB_DST_CCT_MIN, min(_WB_DST_CCT_MAX, 1e6 / max(1e6 / t_ref + mired_shift, 40.0))
        )

        u0, v0 = cls._xy_to_uv(*cls._D65_XY)
        u_ref, v_ref = cls._xy_to_uv(*cls._cct_to_xy(t_ref))
        u_loc, v_loc = cls._xy_to_uv(*cls._cct_to_xy(t_dst))
        u_dst, v_dst = u0 + (u_loc - u_ref), v0 + (v_loc - v_ref)

        if abs(tint) > _EPS:
            u_m, v_m = cls._xy_to_uv(*cls._cct_to_xy(max(_CCT_MIN, t_dst - _WB_TINT_FINITE_DIFF_K)))
            u_p, v_p = cls._xy_to_uv(*cls._cct_to_xy(min(_CCT_MAX, t_dst + _WB_TINT_FINITE_DIFF_K)))
            nx, ny = -(v_p - v_m), (u_p - u_m)
            if ny > 0.0:
                nx, ny = -nx, -ny
            norm_len = max(math.hypot(nx, ny), _NORM_EPS)
            duv = (tint / 100.0) * _WB_TINT_DUV_MAX
            u_dst += duv * nx / norm_len
            v_dst += duv * ny / norm_len

        x_dst, y_dst = cls._uv_to_xy(u_dst, v_dst)

        f64 = {"dtype": torch.float64}
        xyz_src = torch.tensor(cls._xy_to_xyz(*cls._D65_XY), **f64)
        xyz_dst = torch.tensor(cls._xy_to_xyz(x_dst, y_dst), **f64)
        m_s2x = torch.tensor(cls._SRGB_TO_XYZ, **f64)
        m_b = torch.tensor(cls._BRADFORD, **f64)

        lms_src = (m_b @ xyz_src).clamp(min=_SIGMA_EPS)
        lms_dst = (m_b @ xyz_dst).clamp(min=_SIGMA_EPS)
        m_adapt = torch.linalg.inv(m_b) @ torch.diag(lms_dst / lms_src) @ m_b
        m = (torch.linalg.inv(m_s2x) @ m_adapt @ m_s2x).to(device=device, dtype=torch.float32)
        _lru_put(_WB_MATRIX_CACHE, cache_key, m, _MAX_WB_CACHE)
        return m

    @classmethod
    def _get_oklab_matrices(
        cls, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = str(device)
        mats = _lru_get(_OKLAB_MATRIX_CACHE, key)
        if mats is None:
            mats = (
                torch.tensor(cls._LIN_TO_OKLMS, dtype=torch.float32, device=device),
                torch.tensor(cls._OKLMS_TO_LIN, dtype=torch.float32, device=device),
                torch.tensor(cls._OKLMS_TO_LAB, dtype=torch.float32, device=device),
                torch.tensor(cls._LAB_TO_OKLMS, dtype=torch.float32, device=device),
            )
            _lru_put(_OKLAB_MATRIX_CACHE, key, mats, _MAX_WB_CACHE)
        return mats

    @classmethod
    def _apply_oklab_vibrance_saturation(
        cls,
        lin_rgb: torch.Tensor,
        vibrance: float,
        saturation: float,
        skin_protection: float,
    ) -> torch.Tensor:
        m1, m1_inv, m2, m2_inv = cls._get_oklab_matrices(lin_rgb.device)

        lms = torch.matmul(lin_rgb, m1.T)
        lms_cbrt = torch.sign(lms) * lms.abs().pow(1.0 / 3.0)
        lab = torch.matmul(lms_cbrt, m2.T)

        L, a, b = lab[..., 0:1], lab[..., 1:2], lab[..., 2:3]
        C = torch.sqrt(a * a + b * b + 1e-12)

        if abs(saturation) > _EPS:
            if saturation >= 0.0:
                sat_scale = 1.0 + (saturation / 100.0) * _OKLAB_SAT_POS_GAIN
            else:
                sat_scale = max(0.0, 1.0 + (saturation / 100.0))
        else:
            sat_scale = 1.0

        vib_scale = torch.ones_like(C)
        if abs(vibrance) > _EPS:
            vib_norm = vibrance / 100.0
            if vib_norm >= 0.0:
                chroma_weight = (
                    1.0 - torch.clamp(C / _OKLAB_CHROMA_NORM_POS, 0.0, 1.0)
                ) ** _OKLAB_CHROMA_POW
                shadow_guard = torch.clamp(
                    (L - _OKLAB_SHADOW_MIN_L) / _OKLAB_SHADOW_SPAN_L, 0.0, 1.0
                )
                skin_attenuation: Union[float, torch.Tensor] = 1.0
                if skin_protection > _EPS:
                    hue = torch.atan2(b, a)
                    hue_diff = torch.atan2(
                        torch.sin(hue - _OKLAB_SKIN_HUE_RAD),
                        torch.cos(hue - _OKLAB_SKIN_HUE_RAD),
                    )
                    skin_hue_mask = torch.exp(-0.5 * (hue_diff / _OKLAB_SKIN_HUE_SIGMA) ** 2)
                    skin_chroma_mask = (
                        torch.clamp((C - _OKLAB_SKIN_C_MIN) / _OKLAB_SKIN_C_RISE, 0.0, 1.0)
                        * torch.clamp((_OKLAB_SKIN_C_MAX - C) / _OKLAB_SKIN_C_FALL, 0.0, 1.0)
                    )
                    skin_attenuation = 1.0 - skin_protection * skin_hue_mask * skin_chroma_mask
                vib_scale = (
                    1.0
                    + vib_norm * _OKLAB_VIB_POS_GAIN * chroma_weight
                    * shadow_guard * skin_attenuation
                )
            else:
                chroma_weight = 1.0 - 0.50 * torch.clamp(C / _OKLAB_CHROMA_NORM_NEG, 0.0, 1.0)
                vib_scale = torch.clamp(1.0 + vib_norm * _OKLAB_VIB_NEG_GAIN * chroma_weight, min=0.0)

        total_scale = (sat_scale * vib_scale).clamp(0.0, _OKLAB_TOTAL_SCALE_MAX)
        lab_mod = torch.cat([L, a * total_scale, b * total_scale], dim=-1)

        lms_mod = torch.matmul(lab_mod, m2_inv.T)
        lin_mod = torch.matmul(lms_mod * lms_mod * lms_mod, m1_inv.T)

        lin_gray = (L * L * L).clamp(0.0, 1.0)

        delta = lin_mod - lin_gray
        t_high = torch.where(lin_mod > 1.0, (1.0 - lin_gray) / delta.clamp(min=_NORM_EPS), 1.0)
        t_low = torch.where(lin_mod < 0.0, lin_gray / (-delta).clamp(min=_NORM_EPS), 1.0)
        t_gamut = torch.minimum(t_high, t_low).amin(dim=-1, keepdim=True).clamp(0.0, 1.0)
        return (lin_gray + t_gamut * delta).clamp(0.0, 1.0)

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        temperature: float,
        tint: float,
        vibrance: float,
        saturation: float,
        skin_protection: float,
        preserve_luminance: float,
        highlight_protection: float,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
        bypass: bool = False,
    ) -> io.NodeOutput:
        """Apply Bradford white balance and OKLab vibrance/saturation to an IMAGE batch."""
        if bypass:
            return io.NodeOutput(image)

        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] == 0 or image.shape[-1] < 3:
            raise ValueError(
                "BABUL White Balance: 'image' must be a non-empty [B, H, W, C] tensor with C >= 3."
            )
        _validate_exec_ranges(
            cls._PARAM_RANGES,
            {
                "temperature": temperature,
                "tint": tint,
                "vibrance": vibrance,
                "saturation": saturation,
                "skin_protection": skin_protection,
                "preserve_luminance": preserve_luminance,
                "highlight_protection": highlight_protection,
            },
            "BABUL White Balance",
        )

        has_wb = abs(temperature) >= _EPS or abs(tint) >= _EPS
        has_chroma = abs(vibrance) >= _EPS or abs(saturation) >= _EPS
        if not has_wb and not has_chroma:
            return io.NodeOutput(image)

        orig_dtype = image.dtype
        with torch.inference_mode():
            img = image if image.dtype == torch.float32 else image.float()
            if not torch.isfinite(img).all():
                log.warning(
                    "Non-finite values detected in BABUL White Balance input; returning input image."
                )
                return io.NodeOutput(image)

            has_alpha = img.shape[-1] > 3
            lin_orig = _srgb_to_linear(img[..., :3])
            lin_work = lin_orig

            if has_wb:
                m_wb = cls._build_bradford_matrix(temperature, tint, img.device)
                lin_work = torch.matmul(lin_work, m_wb.T).clamp(min=0.0)

                if preserve_luminance > _EPS:
                    y_orig = (
                        _REC709_R * lin_orig[..., 0:1]
                        + _REC709_G * lin_orig[..., 1:2]
                        + _REC709_B * lin_orig[..., 2:3]
                    )
                    y_new = (
                        _REC709_R * lin_work[..., 0:1]
                        + _REC709_G * lin_work[..., 1:2]
                        + _REC709_B * lin_work[..., 2:3]
                    ).clamp(min=_STD_EPS)
                    lum_scale = torch.clamp(
                        y_orig / y_new, min=_WB_LUM_RATIO_MIN, max=_WB_LUM_RATIO_MAX
                    )
                    lin_work = (
                        (1.0 - preserve_luminance) * lin_work
                        + preserve_luminance * lin_work * lum_scale
                    )

                hard = lin_work.clamp(0.0, 1.0)
                if highlight_protection > _EPS:
                    peak = float(m_wb.clamp(min=0.0).sum(dim=1).max().item())
                    soft = _soft_shoulder(lin_work, _HIGHLIGHT_KNEE, peak).clamp(0.0, 1.0)
                    lin_work = (1.0 - highlight_protection) * hard + highlight_protection * soft
                else:
                    lin_work = hard

            if has_chroma:
                lin_work = cls._apply_oklab_vibrance_saturation(
                    lin_work, vibrance, saturation, skin_protection
                )

            m = _prepare_image_mask(
                mask, img.shape[0], img.shape[1], img.shape[2],
                bool(invert_mask), img.device, "BABUL White Balance",
            )
            if m is not None:
                lin_work = lin_work * m + lin_orig * (1.0 - m)

            srgb_out = torch.clamp(_linear_to_srgb(lin_work), 0.0, 1.0)
            if has_alpha:
                srgb_out = torch.cat([srgb_out, img[..., 3:]], dim=-1)

            if not torch.isfinite(srgb_out).all():
                log.warning(
                    "Non-finite values detected in BABUL White Balance output; returning input image."
                )
                return io.NodeOutput(image)

            out = srgb_out if srgb_out.dtype == orig_dtype else srgb_out.to(dtype=orig_dtype)
            return io.NodeOutput(out)