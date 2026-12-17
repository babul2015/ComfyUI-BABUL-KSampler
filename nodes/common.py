"""Shared caches, color-space transforms, range validation, and mask utilities for BABUL nodes."""

# SPDX-License-Identifier: MIT

import logging
import math
import threading
from collections import OrderedDict
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F

log = logging.getLogger("BABUL")

CATEGORY_SAMPLING = "BABUL/sampling"
CATEGORY_IMAGE = "BABUL/image"

_EPS = 1e-4
_SIGMA_EPS = 1e-6
_NORM_EPS = 1e-8
_STD_EPS = 1e-6
_SEED_MASK_64 = 0xFFFFFFFFFFFFFFFF

_MAX_MASK_CACHE = 32
_MAX_WB_CACHE = 64

_REC709_R = 0.2126
_REC709_G = 0.7152
_REC709_B = 0.0722
_HIGHLIGHT_KNEE = 0.85

_SRGB_INV_12_92 = 1.0 / 12.92
_SRGB_INV_1_055 = 1.0 / 1.055
_SRGB_GAMMA = 2.4
_SRGB_INV_GAMMA = 1.0 / 2.4

_TONAL_MASK_MODES = (
    "luminosity_lab_norm",
    "luminosity_lab",
    "luminosity_inverted",
    "highlight_clip",
)
# Matches LayerStyle get_gray_average() mask inclusion threshold (16 / 255).
_LAYERSTYLE_MASK_THRESHOLD = 16.0 / 255.0
_TONAL_SHADOW_RANGE = 0.25
_TONAL_HIST_CHUNK_BATCH = 4

_MISSING = object()
_CACHE_LOCK = threading.Lock()

_OKLAB_MATRIX_CACHE: OrderedDict[
    str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
] = OrderedDict()
_WB_MATRIX_CACHE: OrderedDict[tuple[float, float, str], torch.Tensor] = OrderedDict()
_DI_COEFF_CACHE: OrderedDict[str, torch.Tensor] = OrderedDict()


def _lru_get(cache: OrderedDict[Any, Any], key: Any) -> Any:
    with _CACHE_LOCK:
        val = cache.get(key, _MISSING)
        if val is _MISSING:
            return None
        cache.move_to_end(key)
        return val


def _lru_put(cache: OrderedDict[Any, Any], key: Any, val: Any, max_size: int) -> None:
    with _CACHE_LOCK:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)


def clear_babul_caches() -> None:
    """Clear module-level color, white-balance, and DI grade caches."""
    with _CACHE_LOCK:
        _OKLAB_MATRIX_CACHE.clear()
        _WB_MATRIX_CACHE.clear()
        _DI_COEFF_CACHE.clear()


def _validate_widget_ranges(
    ranges: tuple[tuple[str, float, float], ...], kwargs: dict[str, Any]
) -> Union[bool, str]:
    # Keep ranges synchronized with define_schema() input bounds.
    for key, lo, hi in ranges:
        if key in kwargs:
            try:
                val = float(kwargs[key])
            except (TypeError, ValueError):
                return f"{key} must be a valid number"
            if not math.isfinite(val) or not (lo <= val <= hi):
                return f"{key} must be between {lo} and {hi}"
    return True


def _validate_exec_ranges(
    ranges: tuple[tuple[str, float, float], ...],
    values: dict[str, Any],
    node_name: str,
) -> None:
    for key, lo, hi in ranges:
        raw = values[key]
        try:
            numeric_value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{node_name}: '{key}' must be a valid number, got {raw!r}."
            ) from exc
        if not math.isfinite(numeric_value) or not (lo <= numeric_value <= hi):
            raise ValueError(
                f"{node_name}: '{key}' must be finite and between {lo} and {hi}, "
                f"got {raw}."
            )


def _is_channels_last_4d(m: torch.Tensor, target_hw: Optional[tuple[int, int]] = None) -> bool:
    """Detect ``[B, H, W, C]`` vs ``[B, C, H, W]``, handling ``H in {3, 4}`` safely."""
    c_first_valid = m.shape[1] in (1, 3, 4)
    c_last_valid = m.shape[-1] in (1, 3, 4)

    if target_hw is not None:
        if (m.shape[1], m.shape[2]) == target_hw and c_last_valid:
            return True
        if (m.shape[2], m.shape[3]) == target_hw and c_first_valid:
            return False

    if c_last_valid and not c_first_valid:
        return True
    if c_first_valid and not c_last_valid:
        return False
    if not c_last_valid:
        return False
    if m.shape[1] == 1:
        return False
    return m.shape[-1] == 1


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    c_pos = torch.clamp(c, min=0.0)
    return torch.where(
        c_pos <= 0.04045,
        c_pos * _SRGB_INV_12_92,
        torch.pow((c_pos + 0.055) * _SRGB_INV_1_055, _SRGB_GAMMA),
    )


def _linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c_pos = torch.clamp(c, min=0.0)
    return torch.where(
        c_pos <= 0.0031308,
        c_pos * 12.92,
        1.055 * torch.pow(c_pos, _SRGB_INV_GAMMA) - 0.055,
    )


def _soft_shoulder(x: torch.Tensor, knee: float, peak: float) -> torch.Tensor:
    """Map ``[knee, peak]`` smoothly onto ``[knee, 1]`` (C1 at knee)."""
    if knee >= 1.0 - _SIGMA_EPS or peak <= 1.0 + _SIGMA_EPS:
        return x
    headroom = 1.0 - knee
    span = peak - knee
    r = span / headroom
    xn = torch.clamp((x - knee) * (1.0 / span), 0.0, 1.0)
    g = (r * xn) / (1.0 + (r - 1.0) * xn)
    return torch.where(x > knee, knee + headroom * g, x)


def _prepare_image_mask(
    mask: Optional[torch.Tensor],
    batch_size: int,
    height: int,
    width: int,
    invert_mask: bool,
    device: torch.device,
    node_name: str,
) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    if not torch.is_tensor(mask) or mask.ndim < 2 or mask.numel() == 0:
        raise ValueError(
            f"{node_name}: 'mask' must be a non-empty tensor with at least 2 dimensions."
        )

    # Slice to single channel before device transfer / float32 cast to avoid 4x RGBA overhead.
    if mask.ndim == 2:
        m = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        m = mask.unsqueeze(1)
    elif mask.ndim == 4:
        if _is_channels_last_4d(mask, target_hw=(height, width)):
            m = mask.permute(0, 3, 1, 2)[:, :1, :, :]
        else:
            m = mask[:, :1, :, :]
    else:
        m = mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1]))

    m = m.to(device=device, dtype=torch.float32)
    if not torch.isfinite(m).all():
        raise ValueError(f"{node_name}: 'mask' contains NaN or Inf values.")

    if m.shape[-2] != height or m.shape[-1] != width:
        m = F.interpolate(
            m.contiguous(), size=(height, width), mode="bilinear", align_corners=False
        )

    if m.shape[0] != batch_size:
        if m.shape[0] > batch_size:
            log.warning(
                "%s: mask batch (%d) > image batch (%d); truncating to first %d.",
                node_name,
                m.shape[0],
                batch_size,
                batch_size,
            )
        reps = -(-batch_size // m.shape[0])
        m = m.repeat(reps, 1, 1, 1)[:batch_size]

    # Out-of-place clamp ensures caller's input tensor is never mutated when already float32 on device.
    m = torch.clamp(m, 0.0, 1.0)
    if invert_mask:
        m = 1.0 - m
    return m.permute(0, 2, 3, 1).contiguous()


def _rgb_to_lab_l(srgb: torch.Tensor) -> torch.Tensor:
    """Compute CIE L* normalized to [0, 1] from sRGB [B, H, W, 3] on GPU."""
    lin = _srgb_to_linear(srgb.clamp(0.0, 1.0))
    y = _REC709_R * lin[..., 0] + _REC709_G * lin[..., 1] + _REC709_B * lin[..., 2]
    f_y = torch.where(
        y > 0.008856,
        torch.pow(y.clamp(min=0.008856), 1.0 / 3.0),
        7.787 * y + 16.0 / 116.0,
    )
    return ((116.0 * f_y - 16.0) / 100.0).clamp(0.0, 1.0)


def _normalize_gray_tail(mask_3d: torch.Tensor) -> torch.Tensor:
    """Chunked vectorized 0.05% histogram tail stretch matching LayerStyle normalize_gray."""
    b, h, w = mask_3d.shape
    plane_clamped = mask_3d.clamp(0.0, 1.0)
    out = torch.empty_like(plane_clamped)
    thresh = float(h * w) * 0.0005
    bin_range = torch.arange(256, device=mask_3d.device, dtype=torch.int64).unsqueeze(0)

    for start in range(0, b, _TONAL_HIST_CHUNK_BATCH):
        chunk = plane_clamped[start : start + _TONAL_HIST_CHUNK_BATCH]
        cb = chunk.shape[0]
        flat_idx = (chunk * 255.0).round().to(torch.int64).reshape(cb, -1)
        hist = torch.zeros((cb, 256), device=mask_3d.device, dtype=torch.int32)
        ones = torch.ones((1, 1), device=mask_3d.device, dtype=torch.int32).expand_as(flat_idx)
        hist.scatter_add_(1, flat_idx, ones)

        active = hist > thresh
        masked_low = torch.where(active, bin_range, 256)
        masked_high = torch.where(active, bin_range, -1)
        bmin = masked_low.amin(dim=1).float().view(cb, 1, 1) / 255.0
        bmax = masked_high.amax(dim=1).float().view(cb, 1, 1) / 255.0

        valid = (bmax - bmin) > 1e-6
        span = (bmax - bmin).clamp(min=1e-6)
        stretched = ((chunk.clamp(min=bmin, max=bmax) - bmin) / span).clamp(0.0, 1.0)
        out[start : start + _TONAL_HIST_CHUNK_BATCH] = torch.where(valid, stretched, chunk)

    return out


def _gaussian_blur_2d(mask_3d: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable 1D Gaussian blur matching PIL ImageFilter.GaussianBlur(radius)."""
    if radius <= 0 or mask_3d.shape[-2] < 2 or mask_3d.shape[-1] < 2:
        return mask_3d.clamp(0.0, 1.0)
    sigma = float(radius)
    k_rad = max(1, int(math.ceil(2.0 * sigma)))
    k_rad = min(k_rad, mask_3d.shape[-2] - 1, mask_3d.shape[-1] - 1)
    if k_rad < 1:
        return mask_3d.clamp(0.0, 1.0)

    coords = torch.arange(-k_rad, k_rad + 1, device=mask_3d.device, dtype=torch.float32)
    kernel_1d = torch.exp(-0.5 * (coords / sigma).square())
    kernel_1d = kernel_1d / kernel_1d.sum()

    kx = kernel_1d.view(1, 1, 1, -1)
    ky = kernel_1d.view(1, 1, -1, 1)
    m = mask_3d.unsqueeze(1)
    m = F.conv2d(F.pad(m, (k_rad, k_rad, 0, 0), mode="reflect"), kx)
    m = F.conv2d(F.pad(m, (0, 0, k_rad, k_rad), mode="reflect"), ky)
    return m.clamp_(0.0, 1.0).squeeze(1)


def _build_tonal_masks(
    rgb_srgb: torch.Tensor,
    mask_mode: str,
    clip_threshold: float,
    raw_rgb: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(gate_mask, out_mask)`` in ``[B, H, W]`` for lighting mastering nodes."""
    lab_l = _rgb_to_lab_l(rgb_srgb)
    if mask_mode == "luminosity_lab":
        return lab_l, lab_l
    lab_l_norm = _normalize_gray_tail(lab_l)
    if mask_mode == "luminosity_inverted":
        return lab_l_norm, 1.0 - lab_l_norm
    if mask_mode == "highlight_clip":
        clip_src = raw_rgb if raw_rgb is not None else rgb_srgb
        return lab_l_norm, (clip_src.amax(dim=-1) >= clip_threshold).float()
    return lab_l_norm, lab_l_norm


def _apply_lighting_mastering(
    rgb_base: torch.Tensor,
    l_mask: torch.Tensor,
    tonal_density: float,
    chroma_lock: float,
    shadow_lift: float,
) -> torch.Tensor:
    """Run vectorized GPU L(LAB)-masked Self-Multiply + ColorofShadowHighlightV2."""
    rgb_s = rgb_base.clamp(0.0, 1.0)
    mask_w = l_mask.clamp(0.0, 1.0)
    gate_4d = mask_w.unsqueeze(-1)

    if tonal_density > _EPS:
        # Matches ImageBlendAdvance V2 (multiply, opacity=tonal_density*100, layer_mask=M_lab).
        rgb_mult = torch.lerp(rgb_s, rgb_s * rgb_s, tonal_density * gate_4d)
        if chroma_lock > _EPS:
            lin_base = _srgb_to_linear(rgb_s)
            lin_mult = _srgb_to_linear(rgb_mult)
            y_base = (
                _REC709_R * lin_base[..., 0:1]
                + _REC709_G * lin_base[..., 1:2]
                + _REC709_B * lin_base[..., 2:3]
            ).clamp(min=_STD_EPS)
            y_mult = (
                _REC709_R * lin_mult[..., 0:1]
                + _REC709_G * lin_mult[..., 1:2]
                + _REC709_B * lin_mult[..., 2:3]
            )
            lin_locked = (lin_base * (y_mult / y_base)).clamp(0.0, 1.0)
            rgb_locked = _linear_to_srgb(lin_locked).clamp(0.0, 1.0)
            rgb_mult = torch.lerp(rgb_mult, rgb_locked, chroma_lock)
            del lin_base, lin_mult, y_base, y_mult, lin_locked, rgb_locked
    else:
        rgb_mult = rgb_s

    if shadow_lift <= _EPS:
        return rgb_mult.clamp(0.0, 1.0)

    # Batched LayerStyle get_gray_average + calculate_shadow_highlight_level (zero GPU sync).
    b = rgb_mult.shape[0]
    v_chan = rgb_mult.amax(dim=-1)
    valid_f = (mask_w > _LAYERSTYLE_MASK_THRESHOLD).to(dtype=rgb_mult.dtype)
    count = valid_f.sum(dim=(-2, -1))
    avg_v_norm = torch.where(
        count > 0.5,
        (v_chan * valid_f).sum(dim=(-2, -1)) / count.clamp(min=1.0),
        v_chan.mean(dim=(-2, -1)),
    )

    s_ratio = avg_v_norm.pow(3)
    shadow_level = s_ratio * 100.0 + (1.0 - s_ratio) * 32.0

    # Pass s_lo > s_hi so the keyer returns 1.0 for dark shadow pixels
    # (negative denominator inverts the Rec.709 linear ramp, matching LayerStyle).
    s_base = (shadow_level / 100.0).view(b, 1, 1)
    s_lo = (s_base + _TONAL_SHADOW_RANGE * 0.5).clamp(0.01, 0.99)
    s_hi = (s_base - _TONAL_SHADOW_RANGE * 0.5).clamp(0.01, 0.99)

    alpha = (
        _REC709_R * rgb_mult[..., 0]
        + _REC709_G * rgb_mult[..., 1]
        + _REC709_B * rgb_mult[..., 2]
    )
    denom = s_hi - s_lo
    is_flat = denom.abs() < 1e-6
    safe_denom = torch.where(is_flat, torch.ones_like(denom), denom)
    s_raw = torch.where(
        is_flat,
        (alpha > s_hi).to(dtype=rgb_mult.dtype),
        ((alpha - s_lo) / safe_denom).clamp(0.0, 1.0),
    )
    del alpha, denom, is_flat, safe_denom

    blur_r = (rgb_mult.shape[1] + rgb_mult.shape[2]) // 800
    s_mask = _gaussian_blur_2d(s_raw, blur_r)
    del s_raw

    s_adj = (rgb_mult * (1.0 + shadow_lift)).clamp(0.0, 1.0)
    canvas = torch.lerp(rgb_mult, s_adj, s_mask.unsqueeze(-1))
    return torch.lerp(rgb_mult, canvas, gate_4d).clamp(0.0, 1.0)
