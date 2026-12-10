"""BABUL nodes for ComfyUI: KSampler, KSampler (Mask) and White Balance (V3 API)."""

from typing_extensions import override
from comfy_api.latest import ComfyExtension, io

from .nodes import BabulKSampler, BabulKSamplerMask, BabulWhiteBalance

# Served at /extensions/<this-folder>/ ; contains babul_ksampler.js (invert_mask visibility).
WEB_DIRECTORY = "./web"

# FIX: Expose explicit package metadata required for GitHub release hygiene.
__version__ = "2.1.0"
__author__ = "babul2015"
__license__ = "MIT"
__all__ = ["WEB_DIRECTORY", "comfy_entrypoint", "__version__", "__author__", "__license__"]


class BabulExtension(ComfyExtension):
    """ComfyUI V3 extension registering all BABUL nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Return the list of V3 node classes provided by this extension."""
        return [BabulKSampler, BabulKSamplerMask, BabulWhiteBalance]


async def comfy_entrypoint() -> ComfyExtension:
    """Entry point invoked by ComfyUI V3 extension loader."""
    return BabulExtension()
