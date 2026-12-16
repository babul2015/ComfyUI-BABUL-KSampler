"""BABUL KSampler (Advanced) ComfyUI V3 node."""

# SPDX-License-Identifier: MIT

from typing import Any, Optional, Union

import torch

from comfy_api.latest import io

from .common import CATEGORY_SAMPLING
from .sampling_core import (
    _advanced_sampler_inputs,
    _prepare_latent_with_mask,
    _run_sampler,
    _validate_widget_inputs,
)


class BabulKSamplerAdvanced(io.ComfyNode):
    """ComfyUI V3 Advanced KSampler with step range, leftover noise, and BABUL spectral math."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL KSampler (Advanced)."""
        return io.Schema(
            node_id="BabulKSamplerAdvanced",
            display_name="BABUL KSampler (Advanced)",
            category=CATEGORY_SAMPLING,
            description=(
                "Advanced BABUL KSampler with add_noise, start_at_step, end_at_step, "
                "return_with_leftover_noise, optional latent mask, Fractional Spectral Initial "
                "Noise, 1x Spectral Flow/RES-SDE solver, and post-CFG detail math. Defaults "
                "('off' + 'use_sampler_name' + 'Gaussian') delegate to ComfyUI's stock "
                "common_ksampler."
            ),
            inputs=_advanced_sampler_inputs(),
            outputs=[io.Latent.Output(display_name="LATENT")],
        )

    @classmethod
    def validate_inputs(cls, **kwargs: Any) -> Union[bool, str]:
        """Validate literal widget bounds before execution."""
        return _validate_widget_inputs(**kwargs)

    @classmethod
    def execute(
        cls,
        model: Any,
        add_noise: str,
        noise_seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive: Any,
        negative: Any,
        latent_image: dict[str, Any],
        start_at_step: int,
        end_at_step: int,
        return_with_leftover_noise: str,
        babul_math: Any,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
        custom_solver: Any = None,
        initial_noise: Any = None,
    ) -> io.NodeOutput:
        """Run multi-pass / step-bounded BABUL sampling."""
        if add_noise not in ("enable", "disable"):
            raise ValueError(
                f"BABUL KSampler (Advanced): invalid add_noise value {add_noise!r}."
            )
        if return_with_leftover_noise not in ("disable", "enable"):
            raise ValueError(
                "BABUL KSampler (Advanced): invalid return_with_leftover_noise value "
                f"{return_with_leftover_noise!r}."
            )
        if int(start_at_step) < 0:
            raise ValueError(
                f"BABUL KSampler (Advanced): start_at_step must be >= 0, got {start_at_step}."
            )
        if int(end_at_step) < 0:
            raise ValueError(
                f"BABUL KSampler (Advanced): end_at_step must be >= 0, got {end_at_step}."
            )

        latent = _prepare_latent_with_mask(
            latent_image, mask, bool(invert_mask), "BABUL KSampler (Advanced)"
        )
        disable_noise = add_noise == "disable"
        force_full_denoise = return_with_leftover_noise == "disable"

        out = _run_sampler(
            model,
            noise_seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            latent,
            1.0,
            babul_math,
            custom_solver,
            initial_noise,
            disable_noise=disable_noise,
            start_step=int(start_at_step),
            last_step=int(end_at_step),
            force_full_denoise=force_full_denoise,
        )
        return io.NodeOutput(out)