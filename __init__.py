"""BABUL nodes for ComfyUI: KSampler, KSampler (Mask), White Balance, and Shadow & Clarity (V3 API)."""

# FIX: Declare the repository license in a machine-readable source header.
# SPDX-License-Identifier: MIT

from typing_extensions import override
from comfy_api.latest import ComfyExtension, io

# Served at /extensions/<this-folder>/ ; contains babul_ksampler.js (invert_mask visibility).
WEB_DIRECTORY = "./web"

__version__ = "2.2.1"
__author__ = "babul2015"
__license__ = "MIT"
__all__ = ["WEB_DIRECTORY", "comfy_entrypoint", "__version__", "__author__", "__license__"]


class BabulExtension(ComfyExtension):
    """ComfyUI V3 extension registering all BABUL nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Return the list of V3 node classes provided by this extension."""
        # OPT: Defer importing heavy torch/comfy node module until ComfyUI invokes extension registration.
        from .nodes import (
            BabulKSampler,
            BabulKSamplerMask,
            BabulShadowClarity,
            BabulWhiteBalance,
        )
        return [BabulKSampler, BabulKSamplerMask, BabulWhiteBalance, BabulShadowClarity]


async def comfy_entrypoint() -> ComfyExtension:
    """Entry point invoked by ComfyUI V3 extension loader."""
    return BabulExtension()
