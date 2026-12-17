"""BABUL VAE Decode (Bridge) ComfyUI V3 node: headroom decode + GPU lighting mastering."""

# SPDX-License-Identifier: MIT

import threading
from typing import Any, Union

import torch

from comfy_api.latest import io

from .common import (
    CATEGORY_IMAGE,
    _EPS,
    _TONAL_MASK_MODES,
    _apply_lighting_mastering,
    _build_tonal_masks,
    _soft_shoulder,
    _validate_exec_ranges,
    _validate_widget_ranges,
    log,
)

_TONEMAP_MODES = ("soft_shoulder", "raw_unclamped", "stock_clamp")
# Caps extreme single-pixel VAE spikes so soft_shoulder does not over-compress normal highlights.
_PEAK_HEADROOM_CAP = 2.50

_VAE_PATCH_LOCK = threading.Lock()
_PROBE_CPU_TENSORS = (
    torch.tensor([-1.0], dtype=torch.float32),
    torch.tensor([0.0], dtype=torch.float32),
    torch.tensor([0.5], dtype=torch.float32),
    torch.tensor([1.0], dtype=torch.float32),
    torch.tensor([2.0], dtype=torch.float32),
)


class BabulVAEDecodeBridge(io.ComfyNode):
    """Unclamped VAE decode + L(LAB)-masked Self-Multiply & adaptive Shadow Lift in GPU float32."""

    _PARAM_RANGES = (
        ("shoulder_knee", 0.50, 0.98),
        ("tonal_density", 0.00, 1.00),
        ("chroma_lock", 0.00, 1.00),
        ("shadow_lift", 0.00, 2.00),
        ("clip_threshold", 0.90, 1.05),
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL VAE Decode (Bridge)."""
        return io.Schema(
            node_id="BabulVAEDecodeBridge",
            display_name="BABUL VAE Decode (Bridge)",
            category=CATEGORY_IMAGE,
            description=(
                "Decodes LATENT in float32 GPU without destructive [0, 1] clamping and runs "
                "L(LAB)-masked Self-Multiply + adaptive shadow lift in a single GPU pass."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Vae.Input("vae"),
                io.Boolean.Input(
                    "keep_headroom",
                    default=True,
                    tooltip=(
                        "Temporarily bypasses VAE output clamping during decode to preserve "
                        ">1.0 highlight headroom before soft-shoulder tonemapping."
                    ),
                ),
                io.Combo.Input(
                    "tonemap_mode",
                    options=list(_TONEMAP_MODES),
                    default="soft_shoulder",
                    tooltip=(
                        "Pre-mastering VAE decode mode: soft_shoulder rolls >1.0 smoothly into "
                        "[0, 1]; stock_clamp clamps [0, 1]; raw_unclamped keeps raw floats "
                        "(disable enable_mastering to inspect unclamped >1.0 values)."
                    ),
                ),
                io.Float.Input(
                    "shoulder_knee",
                    default=0.85,
                    min=0.50,
                    max=0.98,
                    step=0.01,
                    tooltip="Threshold above which VAE >1.0 headroom rolls smoothly into 1.0.",
                ),
                io.Boolean.Input(
                    "enable_mastering",
                    default=True,
                    tooltip=(
                        "Enables L(LAB)-masked Self-Multiply and adaptive shadow lift. "
                        "Disable for raw/tonemapped A/B comparison."
                    ),
                ),
                io.Float.Input(
                    "tonal_density",
                    default=0.50,
                    min=0.00,
                    max=1.00,
                    step=0.05,
                    tooltip=(
                        "L(LAB)-masked Self-Multiply density (0.50 = 50% multiply gated by "
                        "L(LAB) luminosity mask, 0.00 = off)."
                    ),
                ),
                io.Float.Input(
                    "chroma_lock",
                    default=0.00,
                    min=0.00,
                    max=1.00,
                    step=0.05,
                    tooltip=(
                        "0.00 = standard RGB Self-Multiply; higher values preserve original "
                        "linear chroma ratios during density compression."
                    ),
                ),
                io.Float.Input(
                    "shadow_lift",
                    default=0.30,
                    min=0.00,
                    max=2.00,
                    step=0.05,
                    tooltip=(
                        "Adaptive shadow brightness lift gated by L(LAB) mask (0.30 = 1.30x "
                        "shadow brightness factor; 0.00 = off)."
                    ),
                ),
                io.Combo.Input(
                    "mask_mode",
                    options=list(_TONAL_MASK_MODES),
                    default="luminosity_lab_norm",
                    tooltip=(
                        "luminosity_lab_norm: tail-normalized CIE L* [0,1] (matches ImageToMask); "
                        "luminosity_lab: raw CIE L* (also used as mastering gate); "
                        "luminosity_inverted: 1 - normalized L*; highlight_clip: >= clip_threshold."
                    ),
                ),
                io.Float.Input(
                    "clip_threshold",
                    default=0.95,
                    min=0.90,
                    max=1.05,
                    step=0.005,
                    tooltip="Threshold used when mask_mode is set to highlight_clip.",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE"),
                io.Mask.Output(display_name="CLIP_MASK"),
                io.String.Output(display_name="RANGE_REPORT"),
            ],
        )

    @classmethod
    def validate_inputs(cls, **kwargs: Any) -> Union[bool, str]:
        """Validate widget ranges before queuing."""
        if "tonemap_mode" in kwargs and kwargs["tonemap_mode"] not in _TONEMAP_MODES:
            return f"Invalid tonemap_mode: {kwargs['tonemap_mode']}"
        if "mask_mode" in kwargs and kwargs["mask_mode"] not in _TONAL_MASK_MODES:
            return f"Invalid mask_mode: {kwargs['mask_mode']}"
        return _validate_widget_ranges(cls._PARAM_RANGES, kwargs)

    @staticmethod
    def _resolve_vae_probe_device(vae: Any) -> torch.device:
        """Infer explicit VAE compute device without blind CUDA fallback."""
        dev = getattr(vae, "device", None)
        if isinstance(dev, torch.device):
            return dev
        first_stage = getattr(vae, "first_stage_model", None)
        if first_stage is not None and hasattr(first_stage, "parameters"):
            try:
                return next(iter(first_stage.parameters())).device
            except StopIteration:
                pass
        return torch.device("cpu")

    @classmethod
    def _probe_and_patch_process_output(cls, vae: Any) -> tuple[Any, str]:
        """Detect known linear VAE normalization and temporarily drop only its final clamp."""
        orig_po = getattr(vae, "process_output", None)
        if not callable(orig_po):
            return None, "no process_output"

        def _eval_probes(
            tensors: tuple[torch.Tensor, ...],
        ) -> tuple[float, float, float, float, float]:
            return (
                float(orig_po(tensors[0].clone()).item()),
                float(orig_po(tensors[1].clone()).item()),
                float(orig_po(tensors[2].clone()).item()),
                float(orig_po(tensors[3].clone()).item()),
                float(orig_po(tensors[4].clone()).item()),
            )

        try:
            pm1, p0, p05, p1, p2 = _eval_probes(_PROBE_CPU_TENSORS)
        except RuntimeError as err:
            target_dev = cls._resolve_vae_probe_device(vae)
            if target_dev.type == "cpu":
                return None, f"custom (probe error: {type(err).__name__})"
            try:
                dev_probes = tuple(t.to(device=target_dev) for t in _PROBE_CPU_TENSORS)
                pm1, p0, p05, p1, p2 = _eval_probes(dev_probes)
            except Exception as retry_err:
                return None, f"custom (probe error: {type(retry_err).__name__})"
        except Exception as err:
            return None, f"custom (probe error: {type(err).__name__})"

        if p2 > 1.05:
            return None, "already unclamped"

        if (
            abs(pm1) < 1e-4
            and abs(p0 - 0.5) < 1e-4
            and abs(p05 - 0.75) < 1e-4
            and abs(p1 - 1.0) < 1e-4
        ):
            # Must be in-place: ComfyUI comfy/sd.py calls self.process_output(pixel_samples[...])
            # without assigning its return value (while older builds assign it; add_/div_ returns img).
            vae.process_output = lambda img: img.add_(1.0).div_(2.0)
            return orig_po, "[-1,1]->[0,1] (unclamped)"

        if (
            abs(pm1) < 1e-4
            and abs(p0) < 1e-4
            and abs(p05 - 0.5) < 1e-4
            and abs(p1 - 1.0) < 1e-4
        ):
            vae.process_output = lambda img: img
            return orig_po, "[0,1] identity (unclamped)"

        return None, "custom preserved"

    @classmethod
    def execute(
        cls,
        samples: dict[str, Any],
        vae: Any,
        keep_headroom: bool = True,
        tonemap_mode: str = "soft_shoulder",
        shoulder_knee: float = 0.85,
        enable_mastering: bool = True,
        tonal_density: float = 0.50,
        chroma_lock: float = 0.00,
        shadow_lift: float = 0.30,
        mask_mode: str = "luminosity_lab_norm",
        clip_threshold: float = 0.95,
    ) -> io.NodeOutput:
        """Decode latent samples, build L(LAB) or clip mask, and run GPU lighting mastering.

        Contract:
        - ``keep_headroom=True`` temporarily unwraps known clamping ``vae.process_output`` paths
          under ``_VAE_PATCH_LOCK`` and cleanly restores the original attribute/descriptor in
          ``finally``.
        - ``tonemap_mode`` selects ``soft_shoulder`` (C1 roll-off above ``shoulder_knee``),
          ``stock_clamp`` (hard ``[0, 1]``), or ``raw_unclamped``.
        - ``enable_mastering=True`` clamps the working plate to ``[0, 1]`` before running
          L(LAB)-masked Self-Multiply and adaptive shadow lift; set ``enable_mastering=False``
          with ``raw_unclamped`` to pass unclipped floats downstream.
        - Supports both 4D ``[B, H, W, C]`` and 5D video outputs (``[B, T, H, W, C]`` and
          ``[B, C, T, H, W]``), preserving alpha/extra channels beyond RGB.
        """
        if not isinstance(samples, dict) or "samples" not in samples:
            raise ValueError("BABUL VAE Decode (Bridge): 'samples' must be a LATENT dict.")
        if vae is None:
            raise ValueError("BABUL VAE Decode (Bridge): 'vae' cannot be None.")
        if tonemap_mode not in _TONEMAP_MODES:
            raise ValueError(
                f"BABUL VAE Decode (Bridge): unknown tonemap_mode {tonemap_mode!r}."
            )
        if mask_mode not in _TONAL_MASK_MODES:
            raise ValueError(
                f"BABUL VAE Decode (Bridge): unknown mask_mode {mask_mode!r}."
            )

        _validate_exec_ranges(
            cls._PARAM_RANGES,
            {
                "shoulder_knee": shoulder_knee,
                "tonal_density": tonal_density,
                "chroma_lock": chroma_lock,
                "shadow_lift": shadow_lift,
                "clip_threshold": clip_threshold,
            },
            "BABUL VAE Decode (Bridge)",
        )

        transform_label = "stock process_output"
        if keep_headroom:
            vae_dict = getattr(vae, "__dict__", None)
            had_own_po = isinstance(vae_dict, dict) and "process_output" in vae_dict
            with _VAE_PATCH_LOCK:
                orig_po, transform_label = cls._probe_and_patch_process_output(vae)
                try:
                    images = vae.decode(samples["samples"])
                finally:
                    if orig_po is not None:
                        if had_own_po:
                            vae.process_output = orig_po
                        elif isinstance(vae_dict, dict) and "process_output" in vae_dict:
                            delattr(vae, "process_output")
        else:
            images = vae.decode(samples["samples"])

        if images.ndim == 5:
            last_dim = images.shape[-1]
            if last_dim in (3, 4) and images.shape[-2] > 4:
                images = images.reshape(-1, images.shape[-3], images.shape[-2], last_dim)
            elif images.shape[1] in (3, 4):
                if last_dim in (3, 4):
                    log.warning(
                        "BABUL VAE Decode (Bridge): 5D output %s is ambiguous; assuming "
                        "[B, C, T, H, W].",
                        tuple(images.shape),
                    )
                images = images.permute(0, 2, 3, 4, 1).reshape(
                    -1, images.shape[-2], images.shape[-1], images.shape[1]
                )
            elif last_dim in (3, 4):
                images = images.reshape(-1, images.shape[-3], images.shape[-2], last_dim)
            else:
                raise ValueError(
                    "BABUL VAE Decode (Bridge): 5D video output has unexpected layout "
                    f"{tuple(images.shape)}; expected 3 or 4 channels."
                )

        if not torch.is_tensor(images) or images.ndim != 4 or images.shape[-1] < 3:
            raise ValueError(
                "BABUL VAE Decode (Bridge): decoded VAE output must be [B, H, W, C] with C >= 3."
            )

        with torch.inference_mode():
            raw = images if images.dtype == torch.float32 else images.float()
            if not torch.isfinite(raw).all():
                log.warning(
                    "BABUL VAE Decode (Bridge): non-finite values detected; sanitizing output."
                )
                raw = torch.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0)

            has_alpha = raw.shape[-1] > 3
            rgb = raw[..., :3]

            raw_min = float(rgb.min().item())
            raw_max = float(rgb.max().item())
            pct_low = float((rgb < 0.0).any(dim=-1).float().mean().item() * 100.0)
            pct_high = float((rgb > 1.0).any(dim=-1).float().mean().item() * 100.0)

            if tonemap_mode == "raw_unclamped":
                rgb_decoded = rgb
            elif tonemap_mode == "stock_clamp":
                rgb_decoded = rgb.clamp(0.0, 1.0)
            else:
                rgb_pos = rgb.clamp(min=0.0)
                peak = min(max(1.0, float(rgb_pos.amax().item())), _PEAK_HEADROOM_CAP)
                if peak > 1.0 + _EPS:
                    rgb_decoded = _soft_shoulder(rgb_pos, shoulder_knee, peak).clamp_(0.0, 1.0)
                else:
                    rgb_decoded = rgb_pos.clamp_(0.0, 1.0)

            gate_mask, out_mask = _build_tonal_masks(
                rgb_decoded, mask_mode, clip_threshold, raw_rgb=rgb
            )

            if enable_mastering:
                rgb_out = _apply_lighting_mastering(
                    rgb_decoded,
                    gate_mask,
                    tonal_density=tonal_density,
                    chroma_lock=chroma_lock,
                    shadow_lift=shadow_lift,
                )
            else:
                rgb_out = rgb_decoded

            out = torch.cat([rgb_out, raw[..., 3:]], dim=-1) if has_alpha else rgb_out
            out_mask = out_mask.contiguous()
            report = (
                f"raw=[{raw_min:.4f}, {raw_max:.4f}] | <0: {pct_low:.2f}% | "
                f">1: {pct_high:.2f}% | density={tonal_density:.2f} | "
                f"shadow={shadow_lift:.2f} | tonemap={tonemap_mode} | "
                f"mask={mask_mode} | {transform_label}"
            )
            return io.NodeOutput(out, out_mask, report)