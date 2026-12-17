"""Modular BABUL node subpackage for ComfyUI (V3 API)."""

# SPDX-License-Identifier: MIT

import importlib
from typing import Any

__version__ = "2.5.0"
__author__ = "babul2015"
__license__ = "MIT"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BabulKSampler": (".ksampler", "BabulKSampler"),
    "BabulKSamplerMask": (".ksampler_mask", "BabulKSamplerMask"),
    "BabulKSamplerAdvanced": (".ksampler_advanced", "BabulKSamplerAdvanced"),
    "BabulDIMasterGrade": (".di_master_grade", "BabulDIMasterGrade"),
    "BabulShadowClarity": (".shadow_clarity", "BabulShadowClarity"),
    "BabulLightingMastering": (".lighting_mastering", "BabulLightingMastering"),
    "BabulVAEDecodeBridge": (".vae_bridge", "BabulVAEDecodeBridge"),
    "sample_babul_spectral_sde": (".sampling_core", "sample_babul_spectral_sde"),
    "clear_babul_caches": (".common", "clear_babul_caches"),
}

__all__ = [
    *list(_LAZY_EXPORTS.keys()),
    "__version__",
    "__author__",
    "__license__",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve node, solver, and cache exports without eager submodule imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path, package=__name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose lazy exports to dir() and IDE introspection without triggering imports."""
    return sorted(set(globals()) | set(__all__))
