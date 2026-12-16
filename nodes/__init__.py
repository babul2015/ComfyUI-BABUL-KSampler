"""Modular BABUL node package for ComfyUI (V3 API)."""

# SPDX-License-Identifier: MIT

import importlib
from typing import Any

from .common import clear_babul_caches

__version__ = "2.5.0"
__author__ = "babul2015"
__license__ = "MIT"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BabulKSampler": (".ksampler", "BabulKSampler"),
    "BabulKSamplerMask": (".ksampler_mask", "BabulKSamplerMask"),
    "BabulKSamplerAdvanced": (".ksampler_advanced", "BabulKSamplerAdvanced"),
    "BabulWhiteBalance": (".white_balance", "BabulWhiteBalance"),
    "BabulShadowClarity": (".shadow_clarity", "BabulShadowClarity"),
    "sample_babul_spectral_sde": (".sampling_core", "sample_babul_spectral_sde"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve node and solver exports without eagerly importing every submodule."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path, package=__name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
