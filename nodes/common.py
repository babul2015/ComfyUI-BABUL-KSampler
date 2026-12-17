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
