"""BABUL KSampler (Mask) ComfyUI V3 node."""

# SPDX-License-Identifier: MIT

from typing import Any, Optional, Union

import torch

from comfy_api.latest import io

from .common import CATEGORY_SAMPLING
from .sampling_core import (
    _prepare_latent_with_mask,
    _run_sampler,
    _sampler_inputs,
    _validate_widget_inputs,
)


class BabulKSamplerMask(io.ComfyNode):
    """ComfyUI V3 KSampler with optional latent mask, invert toggle, and spectral tools."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL KSampler (Mask)."""
        return io.Schema(
            node_id="BabulKSamplerMask",
            display_name="BABUL KSampler (Mask)",
            category=CATEGORY_SAMPLING,
            description=(
                "BABUL KSampler with optional latent inpainting mask support, Fractional "
                "Spectral Initial Noise, and custom Spectral Flow/RES-SDE solver. Denoises "
                "only the masked area (white=1.0) and preserves the rest untouched; invert_mask "
                "is shown only while a mask is connected."
            ),
            inputs=_sampler_inputs(with_mask=True),
            outputs=[io.Latent.Output(display_name="LATENT")],
        )

    @classmethod
    def validate_inputs(cls, **kwargs: Any) -> Union[bool, str]:
        """Validate literal widget bounds before execution."""
        return _validate_widget_inputs(**kwargs)

    @classmethod
    def _prepare_latent_with_mask(
        cls,
        latent_image: dict[str, Any],
        mask: Optional[torch.Tensor],
        invert_mask: bool,
    ) -> dict[str, Any]:
        """Attach a ComfyUI-compatible image or video noise mask to a latent."""
        return _prepare_latent_with_mask(
            latent_image, mask, invert_mask, "BABUL KSampler (Mask)"
        )

    @classmethod
    def execute(
        cls,
        model: Any,
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive: Any,
        negative: Any,
        latent_image: dict[str, Any],
        denoise: float,
        babul_math: Any,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
        custom_solver: Any = None,
        initial_noise: Any = None,
    ) -> io.NodeOutput:
        """Prepare optional latent mask and run BABUL sampling."""
        latent = cls._prepare_latent_with_mask(latent_image, mask, bool(invert_mask))
        out = _run_sampler(
            model, seed, steps, cfg, sampler_name, scheduler,
            positive, negative, latent, denoise, babul_math,
            custom_solver, initial_noise,
        )
        return io.NodeOutput(out)