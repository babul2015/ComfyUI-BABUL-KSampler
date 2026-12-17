"""BABUL KSampler ComfyUI V3 node."""

# SPDX-License-Identifier: MIT

from typing import Any, Union

from comfy_api.latest import io

from .common import CATEGORY_SAMPLING
from .sampling_core import (
    _run_sampler,
    _sampler_inputs,
    _validate_latent_samples,
    _validate_widget_inputs,
)


class BabulKSampler(io.ComfyNode):
    """ComfyUI V3 KSampler with Fractional Spectral Initial Noise, solver & detail math."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL KSampler."""
        return io.Schema(
            node_id="BabulKSampler",
            display_name="BABUL KSampler",
            category=CATEGORY_SAMPLING,
            description=(
                "Enhanced ComfyUI V3 KSampler featuring Fractional Spectral Initial Noise, "
                "optional 1x-speed Spectral Flow/RES-SDE solver, and post-CFG detail math "
                "(Band-Pass 2D FFT, OLS, EMA, orthogonal CFG, x0-space std matching). "
                "With default settings ('off' + 'use_sampler_name' + 'Gaussian'), sampling "
                "delegates directly to ComfyUI's stock common_ksampler."
            ),
            inputs=_sampler_inputs(with_mask=False),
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
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive: Any,
        negative: Any,
        latent_image: dict[str, Any],
        denoise: float,
        babul_math: Any = None,
        custom_solver: Any = None,
        initial_noise: Any = None,
    ) -> io.NodeOutput:
        """Run sampling with optional BABUL initial noise, solver, and guidance patches."""
        out = _run_sampler(
            model=model,
            seed=seed,
            steps=steps,
            cfg=cfg,
            sampler_name=sampler_name,
            scheduler=scheduler,
            positive=positive,
            negative=negative,
            latent_image=latent_image,
            denoise=denoise,
            babul_math=babul_math,
            custom_solver=custom_solver,
            initial_noise=initial_noise,
            node_name="BABUL KSampler",
        )

        if not isinstance(out, dict) or "samples" not in out:
            raise RuntimeError(
                f"{cls.__name__}: sampler core returned an invalid LATENT payload."
            )
        _validate_latent_samples(out["samples"], node_name="BABUL KSampler")

        return io.NodeOutput(out)
