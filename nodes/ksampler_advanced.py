"""BABUL KSampler (Advanced) ComfyUI V3 node."""

# SPDX-License-Identifier: MIT

from typing import Any, Literal, Optional, TypedDict, Union

import torch

from comfy_api.latest import io

from .common import CATEGORY_SAMPLING, _SEED_MASK_64, _SIGMA_EPS, log
from .sampling_core import (
    _advanced_sampler_inputs,
    _prepare_latent_with_mask,
    _resolve_initial_noise_beta,
    _run_sampler,
    _validate_widget_inputs,
)

_NODE_NAME = "BABUL KSampler (Advanced)"


class _LatentDict(TypedDict, total=False):
    samples: Any
    noise_mask: torch.Tensor
    batch_index: list[int]
    downscale_ratio_spacial: int
    downscale_ratio_temporal: int


def _coerce_int(value: Any, name: str) -> int:
    """Strictly convert widget/API numeric values to int without silent float truncation."""
    if isinstance(value, bool):
        raise ValueError(f"{_NODE_NAME}: '{name}' must be an integer, got bool {value!r}.")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(
                f"{_NODE_NAME}: '{name}' must be an integer, got non-integer float {value!r}."
            )
        return int(value)
    return int(value)


class BabulKSamplerAdvanced(io.ComfyNode):
    """ComfyUI V3 Advanced KSampler with step range, leftover noise, and BABUL spectral math."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL KSampler (Advanced)."""
        inputs = _advanced_sampler_inputs()
        for inp in inputs:
            if getattr(inp, "id", None) == "end_at_step":
                inp.tooltip = (
                    "Schedule step index at which denoising stops "
                    "(values >= steps effectively mean 'all remaining steps'; "
                    "values <= start_at_step act as a pass-through no-op)."
                )
                break

        return io.Schema(
            node_id="BabulKSamplerAdvanced",
            display_name=_NODE_NAME,
            category=CATEGORY_SAMPLING,
            description=(
                "Advanced BABUL KSampler with add_noise, start_at_step, end_at_step, "
                "return_with_leftover_noise, optional latent mask, Fractional Spectral Initial "
                "Noise, 1x Spectral Flow/RES-SDE solver, and post-CFG detail math. Defaults "
                "('off' + 'use_sampler_name' + 'Gaussian') delegate to ComfyUI's stock "
                "common_ksampler."
            ),
            inputs=inputs,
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
        add_noise: Literal["enable", "disable"],
        noise_seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive: Any,
        negative: Any,
        latent_image: _LatentDict,
        start_at_step: int,
        end_at_step: int,
        return_with_leftover_noise: Literal["disable", "enable"],
        babul_math: Any,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
        custom_solver: Any = None,
        initial_noise: Any = None,
    ) -> io.NodeOutput:
        """Run multi-pass / step-bounded BABUL sampling.

        Contract:
        - ``denoise`` is fixed to ``1.0`` so the full sigma schedule is generated and then
          sliced by ``[start_at_step, end_at_step]``, matching stock ``KSamplerAdvanced``.
        - ``add_noise='enable'`` injects fresh initial noise (optionally shaped via
          ``initial_noise``); ``add_noise='disable'`` continues denoising an existing noisy
          latent without injecting new noise.
        - ``return_with_leftover_noise='enable'`` preserves remaining noise at ``end_at_step``
          for a downstream refinement pass; ``'disable'`` forces full denoising to ``sigma=0``.
        - When ``start_at_step >= end_at_step`` or ``start_at_step >= steps``, logs a warning
          and acts as a pass-through no-op to preserve ComfyUI multi-pass graph compatibility.
        """
        if add_noise not in ("enable", "disable"):
            raise ValueError(f"{_NODE_NAME}: invalid add_noise value {add_noise!r}.")
        if return_with_leftover_noise not in ("disable", "enable"):
            raise ValueError(
                f"{_NODE_NAME}: invalid return_with_leftover_noise value "
                f"{return_with_leftover_noise!r}."
            )

        seed_i = _coerce_int(noise_seed, "noise_seed")
        steps_i = _coerce_int(steps, "steps")
        start_i = _coerce_int(start_at_step, "start_at_step")
        end_i = _coerce_int(end_at_step, "end_at_step")

        if start_i < 0:
            raise ValueError(f"{_NODE_NAME}: start_at_step must be >= 0, got {start_i}.")
        if end_i < 0:
            raise ValueError(f"{_NODE_NAME}: end_at_step must be >= 0, got {end_i}.")

        if seed_i < 0:
            log.warning(
                "%s: negative noise_seed (%d) masked to 64-bit unsigned (%d).",
                _NODE_NAME,
                seed_i,
                seed_i & _SEED_MASK_64,
            )

        latent = _prepare_latent_with_mask(
            latent_image, mask, bool(invert_mask), _NODE_NAME
        )
        disable_noise = add_noise == "disable"
        force_full_denoise = return_with_leftover_noise == "disable"

        if disable_noise and initial_noise is not None:
            canonical_mode, beta = _resolve_initial_noise_beta(
                initial_noise, node_name=_NODE_NAME
            )
            if abs(beta) > _SIGMA_EPS:
                log.info(
                    "%s: add_noise='disable' ignores initial_noise=%r because no fresh initial "
                    "noise is injected.",
                    _NODE_NAME,
                    canonical_mode,
                )

        if start_i >= end_i or start_i >= steps_i:
            log.warning(
                "%s: step range [%d, %d) over %d steps yields 0 active steps; "
                "returning latent unchanged (pass-through).",
                _NODE_NAME,
                start_i,
                end_i,
                steps_i,
            )

        out = _run_sampler(
            model=model,
            seed=seed_i,
            steps=steps_i,
            cfg=cfg,
            sampler_name=sampler_name,
            scheduler=scheduler,
            positive=positive,
            negative=negative,
            latent_image=latent,
            denoise=1.0,
            babul_math=babul_math,
            custom_solver=custom_solver,
            initial_noise=initial_noise,
            disable_noise=disable_noise,
            start_step=start_i,
            last_step=end_i,
            force_full_denoise=force_full_denoise,
            node_name=_NODE_NAME,
        )
        return io.NodeOutput(out)
