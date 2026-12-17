"""BABUL nodes for ComfyUI: KSamplers, White Balance, and Shadow & Clarity (V3 API)."""

# SPDX-License-Identifier: MIT
"""BABUL nodes for ComfyUI: KSamplers, DI Master Grade, and Shadow & Clarity (V3 API)."""

# SPDX-License-Identifier: MIT

import importlib
import logging

try:
    from typing import override
except ImportError:
    try:
        from typing_extensions import override
    except ImportError:
        from typing import TypeVar

        _F = TypeVar("_F")

        def override(fn: _F) -> _F:
            """Identity fallback when neither typing.override nor typing_extensions is installed."""
            return fn

try:
    from comfy_api.latest import ComfyExtension, io
except ImportError as exc:
    raise ImportError(
        "ComfyUI-BABUL-KSampler requires a ComfyUI build that provides comfy_api.latest (V3 API). "
        "Please update ComfyUI to a newer version."
    ) from exc

# Served at /extensions/<this-folder>/ ; contains babul_ksampler.js (mask & bypass LED UI).
WEB_DIRECTORY = "./web"

__version__ = "2.5.0"
__author__ = "babul2015"
__license__ = "MIT"
__all__ = ["WEB_DIRECTORY", "comfy_entrypoint", "__version__", "__author__", "__license__"]

log = logging.getLogger("BABUL")

_NODE_SPECS: tuple[tuple[str, str], ...] = (
    (".nodes.ksampler", "BabulKSampler"),
    (".nodes.ksampler_mask", "BabulKSamplerMask"),
    (".nodes.ksampler_advanced", "BabulKSamplerAdvanced"),
    (".nodes.di_master_grade", "BabulDIMasterGrade"),
    (".nodes.shadow_clarity", "BabulShadowClarity"),
    (".nodes.lighting_mastering", "BabulLightingMastering"),
    (".nodes.vae_bridge", "BabulVAEDecodeBridge"),
)


class BabulExtension(ComfyExtension):
    """ComfyUI V3 extension registering all BABUL nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Load each BABUL node module independently so an issue in one does not block others."""
        pkg = __package__ or __name__
        loaded: list[type[io.ComfyNode]] = []
        for module_name, class_name in _NODE_SPECS:
            try:
                module = importlib.import_module(module_name, package=pkg)
                cls = getattr(module, class_name)
                if not (isinstance(cls, type) and issubclass(cls, io.ComfyNode)):
                    log.error(
                        "BABUL: %s.%s is not an io.ComfyNode subclass; skipping registration.",
                        module_name,
                        class_name,
                    )
                    continue
                loaded.append(cls)
            except Exception:
                log.exception("Failed to load BABUL node %s from %s.", class_name, module_name)

        if not loaded:
            log.error(
                "BABUL: no nodes were loaded (all %d failed). Check earlier exceptions for missing "
                "dependencies (torch, tqdm, comfy_api).",
                len(_NODE_SPECS),
            )
        elif len(loaded) < len(_NODE_SPECS):
            log.warning(
                "BABUL: only %d/%d nodes loaded; some BABUL features are unavailable.",
                len(loaded),
                len(_NODE_SPECS),
            )
        return loaded


async def comfy_entrypoint() -> ComfyExtension:
    """Entry point invoked by ComfyUI V3 extension loader."""
    return BabulExtension()
import importlib
import logging

try:
    from typing import override
except ImportError:
    try:
        from typing_extensions import override
    except ImportError:
        def override"""BABUL nodes for ComfyUI: KSamplers, DI Master Grade, and Shadow & Clarity (V3 API)."""

# SPDX-License-Identifier: MIT

import importlib
import logging

try:
    from typing import override
except ImportError:
    try:
        from typing_extensions import override
    except ImportError:
        from typing import TypeVar

        _F = TypeVar("_F")

        def override(fn: _F) -> _F:
            """Identity fallback when neither typing.override nor typing_extensions is installed."""
            return fn

try:
    from comfy_api.latest import ComfyExtension, io
except ImportError as exc:
    raise ImportError(
        "ComfyUI-BABUL-KSampler requires a ComfyUI build that provides comfy_api.latest (V3 API). "
        "Please update ComfyUI to a newer version."
    ) from exc

# Served at /extensions/<this-folder>/ ; contains babul_ksampler.js (mask & bypass LED UI).
WEB_DIRECTORY = "./web"

__version__ = "2.5.0"
__author__ = "babul2015"
__license__ = "MIT"
__all__ = ["WEB_DIRECTORY", "comfy_entrypoint", "__version__", "__author__", "__license__"]

log = logging.getLogger("BABUL")

_NODE_SPECS: tuple[tuple[str, str], ...] = (
    (".nodes.ksampler", "BabulKSampler"),
    (".nodes.ksampler_mask", "BabulKSamplerMask"),
    (".nodes.ksampler_advanced", "BabulKSamplerAdvanced"),
    (".nodes.di_master_grade", "BabulDIMasterGrade"),
    (".nodes.shadow_clarity", "BabulShadowClarity"),
)


class BabulExtension(ComfyExtension):
    """ComfyUI V3 extension registering all BABUL nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Load each BABUL node module independently so an issue in one does not block others."""
        pkg = __package__ or __name__
        loaded: list[type[io.ComfyNode]] = []
        for module_name, class_name in _NODE_SPECS:
            try:
                module = importlib.import_module(module_name, package=pkg)
                cls = getattr(module, class_name)
                if not (isinstance(cls, type) and issubclass(cls, io.ComfyNode)):
                    log.error(
                        "BABUL: %s.%s is not an io.ComfyNode subclass; skipping registration.",
                        module_name,
                        class_name,
                    )
                    continue
                loaded.append(cls)
            except Exception:
                log.exception("Failed to load BABUL node %s from %s.", class_name, module_name)

        if not loaded:
            log.error(
                "BABUL: no nodes were loaded (all %d failed). Check earlier exceptions for missing "
                "dependencies (torch, tqdm, comfy_api).",
                len(_NODE_SPECS),
            )
        elif len(loaded) < len(_NODE_SPECS):
            log.warning(
                "BABUL: only %d/%d nodes loaded; some BABUL features are unavailable.",
                len(loaded),
                len(_NODE_SPECS),
            )
        return loaded


async def comfy_entrypoint() -> ComfyExtension:
    """Entry point invoked by ComfyUI V3 extension loader."""
    return BabulExtension()(fn):  # type: ignore[misc]
            """No-op fallback when neither typing.override nor typing_extensions is installed."""
            return fn

try:
    from comfy_api.latest import ComfyExtension, io
except ImportError as exc:
    raise ImportError(
        "ComfyUI-BABUL-KSampler requires a ComfyUI build that provides comfy_api.latest (V3 API). "
        "Please update ComfyUI to a newer version."
    ) from exc

# Served at /extensions/<this-folder>/ ; contains babul_ksampler.js (mask & bypass LED UI).
WEB_DIRECTORY = "./web"

__version__ = "2.5.0"
__author__ = "babul2015"
__license__ = "MIT"
__all__ = ["WEB_DIRECTORY", "comfy_entrypoint", "__version__", "__author__", "__license__"]

log = logging.getLogger("BABUL")


class BabulExtension(ComfyExtension):
    """ComfyUI V3 extension registering all BABUL nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Load each BABUL node module independently so an issue in one does not block others."""
        node_specs = (
            (".nodes.ksampler", "BabulKSampler"),
            (".nodes.ksampler_mask", "BabulKSamplerMask"),
            (".nodes.ksampler_advanced", "BabulKSamplerAdvanced"),
            (".nodes.white_balance", "BabulWhiteBalance"),
            (".nodes.shadow_clarity", "BabulShadowClarity"),
        )
        pkg = __package__ or __name__
        loaded: list[type[io.ComfyNode]] = []
        for module_name, class_name in node_specs:
            try:
                module = importlib.import_module(module_name, package=pkg)
                loaded.append(getattr(module, class_name))
            except Exception:
                log.exception("Failed to load BABUL node %s from %s.", class_name, module_name)
        return loaded


async def comfy_entrypoint() -> ComfyExtension:
    """Entry point invoked by ComfyUI V3 extension loader."""
    return BabulExtension()
