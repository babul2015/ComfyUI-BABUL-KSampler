"""BABUL nodes for ComfyUI (V3 API).

Nodes
-----
* BABUL KSampler         - KSampler with optional custom Spectral Flow/RES-SDE solver & detail math.
* BABUL KSampler (Mask)  - same, with an optional latent denoise mask.
* BABUL White Balance    - Bradford white balance + OKLab vibrance / saturation.
* BABUL Shadow & Clarity - Guided-filter backlit shadow recovery, active highlights, clarity, and shadow denoise.

Credits / inspirations: Bjorn Ottosson (OKLab), Bradford chromatic adaptation,
Kim et al. Planckian-locus approximation, He et al. Guided Filter,
DPM-Solver++ 2M / Exponential SDEs, APG (adaptive projected guidance),
CFG-Zero* (optimal uncond scaling), Detail Daemon (sigma shifting idea).
"""

# SPDX-License-Identifier: MIT

import inspect
import logging
import math
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from tqdm.auto import trange

import comfy.model_sampling
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview
import nodes
from comfy.k_diffusion import sampling as k_diffusion_sampling
from comfy_api.latest import io

__version__ = "2.4.1"
__author__ = "babul2015"
__license__ = "MIT"

log = logging.getLogger("BABUL")

CATEGORY_SAMPLING = "BABUL/sampling"
CATEGORY_IMAGE = "BABUL/image"

_EPS = 1e-4
_SIGMA_EPS = 1e-6
_NORM_EPS = 1e-8
_STD_EPS = 1e-6
_FALLBACK_LAST_STEP_REM = 0.05

_SEED_MASK_64 = 0xFFFFFFFFFFFFFFFF
_RNG_SEED_MASK_31 = 0x7FFFFFFF
_MICRO_NOISE_SIGMA_SCALE = 10000

# Schedule & envelope constants
_TURBO_RAMP_IN_WIDTH = 0.15
_TURBO_RAMP_OUT_WIDTH = 0.10
_TURBO_MIN_REM = 0.01

_CFG_FFT_START_REM = 0.85
_CFG_FFT_RAMP_IN = 0.15
_CFG_FFT_RAMP_OUT = 0.10
_CFG_EMA_END_REM = 0.05
_CFG_EMA_RAMP_SPAN = 0.20

_NOISE_REM_MIN = 0.15
_NOISE_REM_MAX = 0.65
_NOISE_REM_SPAN = 0.50
_NOISE_AMP_SCALE = 0.12

_SHIFT_REM_MIN = 0.10
_SHIFT_REM_MAX = 0.85
_SHIFT_REM_SPAN = 0.75
_SHIFT_SCALE_MIN = 0.70
_SHIFT_SCALE_MAX = 1.30

# Band-pass FFT & Spectral Solver constants
_FFT_RISE_WIDTH = 0.35
_FFT_FALL_TOP = 1.15
_FFT_FALL_WIDTH = 0.30
_SOLVER_HP_RAMP = 0.15
_SOLVER_ETA_RAMP = 0.12
_SOLVER_KAPPA_MAX = 0.75
_SOLVER_FLOW_ALPHA_MAX = 0.95
_MAX_MASK_CACHE = 32
_MAX_WB_CACHE = 64

# CFG guidance clamps
_OLS_ALPHA_MIN = 0.25
_OLS_ALPHA_MAX = 2.00
_RESCALE_RATIO_MIN = 0.25
_RESCALE_RATIO_MAX = 2.00

# Color science / OKLab / Bradford constants
_REC709_R = 0.2126
_REC709_G = 0.7152
_REC709_B = 0.0722

_CCT_MIN = 1667.0
_CCT_MAX = 25000.0
_WB_REF_CCT = 6500.0
_WB_DST_CCT_MIN = 2000.0
_WB_DST_CCT_MAX = 24000.0
_WB_MIRED_WARM_SLOPE = 1.10
_WB_MIRED_COOL_SLOPE = 0.85
_WB_TINT_DUV_MAX = 0.035
_WB_TINT_FINITE_DIFF_K = 50.0
_WB_LUM_RATIO_MIN = 0.50
_WB_LUM_RATIO_MAX = 2.00
_HIGHLIGHT_KNEE = 0.85

_OKLAB_SAT_POS_GAIN = 0.85
_OKLAB_CHROMA_NORM_POS = 0.26
_OKLAB_CHROMA_POW = 1.40
_OKLAB_CHROMA_NORM_NEG = 0.28
_OKLAB_VIB_POS_GAIN = 1.15
_OKLAB_VIB_NEG_GAIN = 0.65
_OKLAB_SHADOW_MIN_L = 0.05
_OKLAB_SHADOW_SPAN_L = 0.12
_OKLAB_SKIN_HUE_RAD = 0.78
_OKLAB_SKIN_HUE_SIGMA = 0.40
_OKLAB_SKIN_C_MIN = 0.01
_OKLAB_SKIN_C_RISE = 0.03
_OKLAB_SKIN_C_MAX = 0.20
_OKLAB_SKIN_C_FALL = 0.07
_OKLAB_TOTAL_SCALE_MAX = 3.00

# Shadow & Clarity constants
_SC_GAMMA = 2.2
_SC_Y_EPS = 1e-7
_SC_Y_OUT_MAX = 1.50
_SC_RATIO_Y_MIN = 1e-5
_SC_RATIO_GAIN_MAX = 4.0
_SC_MACRO_RADIUS_FRAC = 0.035
_SC_MACRO_RADIUS_MIN = 2
_SC_MACRO_RADIUS_MAX = 64
_SC_MICRO_RADIUS_FRAC = 0.008
_SC_MICRO_RADIUS_MIN = 1
_SC_MICRO_RADIUS_MAX = 14
_SC_GUIDED_EPS_MACRO = 0.012
_SC_GUIDED_EPS_MICRO = 0.004
_SC_DENOISE_POW = 1.6
_SC_SHADOW_LIFT_GAIN = 1.35
_SC_SHADOW_HIGH_POW = 2.2
_SC_SHADOW_LOW_POW = 0.55
_SC_HL_PULL_GAIN = 0.28
_SC_HL_PULL_POW = 2.2
_SC_HL_PULL_TAPER = 0.35
_SC_HL_PUSH_GAIN = 0.25
_SC_HL_PUSH_POW = 1.8
_SC_HL_PUSH_SOFT_POW = 0.75
_SC_CLARITY_GAIN = 0.65
_SC_DETAIL_GAIN = 0.65
_SC_DETAIL_GATE_MIN = 0.06
_SC_DETAIL_GATE_SPAN = 0.14
_SC_CHROMA_COMP_GAIN = 0.18
_SC_CHROMA_COMP_POW = 1.5
_SC_PEAK_CLARITY_MARGIN = 0.75
_SC_PEAK_DETAIL_MARGIN = 0.50
_SC_PEAK_SHADOW_MARGIN = 0.75
_SC_PEAK_HIGHLIGHT_MARGIN = 0.30

_MULTI_EVAL_SAMPLERS = frozenset({
    "heun", "heunpp2",
    "dpm_2", "dpm_2_ancestral",
    "dpm_fast", "dpm_adaptive",
    "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_sde", "dpmpp_sde_gpu",
    "seeds_2", "seeds_3",
    "exp_heun_2_x0", "exp_heun_2_x0_sde",
    "sa_solver_pece",
    "restart",
})

_SCHEDULE_FREE_SAMPLERS = frozenset({"dpm_fast", "dpm_adaptive"})

_FIX_EMPTY_PARAMS = frozenset(inspect.signature(comfy.sample.fix_empty_latent_channels).parameters)
_LATENT_RATIO_KEYS = ("downscale_ratio_spacial", "downscale_ratio_temporal")

_OKLAB_MATRIX_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_WB_MATRIX_CACHE: dict[tuple[float, float, str], torch.Tensor] = {}


# --------------------------------------------------------------------------- #
# Shared image & mask utilities
# --------------------------------------------------------------------------- #
def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    c_pos = torch.clamp(c, min=0.0)
    return torch.where(c_pos <= 0.04045, c_pos / 12.92, torch.pow((c_pos + 0.055) / 1.055, 2.4))


def _linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c_pos = torch.clamp(c, min=0.0)
    return torch.where(c_pos <= 0.0031308, c_pos * 12.92, 1.055 * torch.pow(c_pos, 1.0 / 2.4) - 0.055)


def _soft_shoulder(x: torch.Tensor, knee: float, peak: float) -> torch.Tensor:
    """Map ``[knee, peak]`` smoothly onto ``[knee, 1]`` (C1 at knee)."""
    if peak <= 1.0 + _SIGMA_EPS:
        return x
    r = (peak - knee) / (1.0 - knee)
    xn = torch.clamp((x - knee) / (peak - knee), 0.0, 1.0)
    g = r * xn / (1.0 + (r - 1.0) * xn)
    return torch.where(x > knee, knee + (1.0 - knee) * g, x)


def _prepare_image_mask(
    mask: Optional[torch.Tensor],
    batch_size: int,
    height: int,
    width: int,
    invert_mask: bool,
    device: torch.device,
    node_name: str,
) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    if not torch.is_tensor(mask) or mask.ndim < 2 or mask.numel() == 0:
        raise ValueError(f"{node_name}: 'mask' must be a non-empty tensor with at least 2 dimensions.")

    m = mask.to(device=device, dtype=torch.float32)
    if not torch.isfinite(m).all():
        raise ValueError(f"{node_name}: 'mask' contains NaN or Inf values.")
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim == 4:
        if m.shape[-1] in (1, 3, 4) and m.shape[1] not in (1, 3, 4):
            m = m.permute(0, 3, 1, 2)[:, :1, :, :]
        else:
            m = m[:, :1, :, :]
    else:
        m = m.reshape((-1, 1, m.shape[-2], m.shape[-1]))

    if m.shape[-2] != height or m.shape[-1] != width:
        m = F.interpolate(m, size=(height, width), mode="bilinear", align_corners=False)

    if m.shape[0] != batch_size:
        reps = -(-batch_size // m.shape[0])
        m = m.repeat(reps, 1, 1, 1)[:batch_size]

    m = torch.clamp(m, 0.0, 1.0)
    if invert_mask:
        m = 1.0 - m
    return m.permute(0, 2, 3, 1)


# --------------------------------------------------------------------------- #
# Schedule, FFT & Custom Spectral Flow/RES-SDE Solver
# --------------------------------------------------------------------------- #
class _ScheduleTracker:
    """Maps the current sigma to remaining progress (1.0 first step -> 0.0 last step)."""

    def __init__(self, is_flow: bool, sigma_max: float, use_schedule: bool = True) -> None:
        self.is_flow = is_flow
        self.sigma_max = max(float(sigma_max), _SIGMA_EPS)
        self.use_schedule = use_schedule
        self._start_norm: Optional[float] = None

    def _sigma_norm(self, sigma: float) -> float:
        if self.is_flow:
            return min(1.0, max(0.0, sigma / self.sigma_max))
        denom = max(math.atan(self.sigma_max), _SIGMA_EPS)
        return min(1.0, max(0.0, math.atan(max(sigma, 0.0)) / denom))

    def progress(
        self, cur_sigma: float, transformer_options: Optional[dict[str, Any]]
    ) -> tuple[float, bool, int]:
        """Return ``(remaining_progress, is_last_step, step_index)``.

        ``step_index`` is ``-1`` when no ``sample_sigmas`` schedule is available.
        """
        sample_sigmas = None
        if self.use_schedule and transformer_options:
            sample_sigmas = transformer_options.get("sample_sigmas", None)

        if sample_sigmas is not None and len(sample_sigmas) >= 2:
            active = sample_sigmas[:-1]
            total = len(active)
            idx = int((active.float() - cur_sigma).abs().argmin().item())
            rem = 1.0 - idx / max(total - 1, 1)
            return rem, idx >= total - 1, idx

        norm = self._sigma_norm(cur_sigma)
        if self._start_norm is None:
            self._start_norm = max(norm, _SIGMA_EPS)
        rem = min(1.0, max(0.0, norm / self._start_norm))
        return rem, rem <= _FALLBACK_LAST_STEP_REM, -1


class _BandPass:
    """Band-pass 2D FFT gain with a bounded radial mask cache and CPU fallback."""

    def __init__(self) -> None:
        self._cache: dict[tuple[int, int, str, float], torch.Tensor] = {}

    def _mask(self, h: int, w: int, device: torch.device, radius_start: float) -> torch.Tensor:
        key = (h, w, str(device), radius_start)
        mask = self._cache.get(key)
        if mask is None:
            if len(self._cache) >= _MAX_MASK_CACHE:
                self._cache.pop(next(iter(self._cache)))
            cy, cx = h // 2, w // 2
            yy = torch.arange(h, device=device, dtype=torch.float32).view(-1, 1) - cy
            xx = torch.arange(w, device=device, dtype=torch.float32).view(1, -1) - cx
            radius = torch.sqrt((yy / max(cy, 1)) ** 2 + (xx / max(cx, 1)) ** 2)
            rise = torch.clamp((radius - radius_start) / _FFT_RISE_WIDTH, 0.0, 1.0)
            fall = torch.clamp((_FFT_FALL_TOP - radius) / _FFT_FALL_WIDTH, 0.0, 1.0)
            mask = rise * fall
            self._cache[key] = mask
        return mask

    def _filter(self, tensor: torch.Tensor, boost: float, radius_start: float) -> torch.Tensor:
        h, w = tensor.shape[-2], tensor.shape[-1]
        gain = 1.0 + (boost - 1.0) * self._mask(h, w, tensor.device, radius_start)
        freq = torch.fft.fftshift(torch.fft.fft2(tensor, norm="ortho"), dim=(-2, -1))
        out = torch.fft.ifft2(torch.fft.ifftshift(freq * gain, dim=(-2, -1)), norm="ortho")
        return out.real

    def boost(self, tensor: torch.Tensor, boost: float, radius_start: float) -> torch.Tensor:
        """Apply radial band-pass FFT amplification on the last two spatial dimensions."""
        if abs(boost - 1.0) <= _EPS or tensor.ndim < 4:
            return tensor
        t_f32 = tensor if tensor.dtype == torch.float32 else tensor.float()
        try:
            return self._filter(t_f32, boost, radius_start)
        except RuntimeError as err:
            oom_cls = getattr(torch, "OutOfMemoryError", ())
            is_oom = (isinstance(err, oom_cls) if oom_cls else False) or "out of memory" in str(err).lower()
            if tensor.device.type == "cpu" or is_oom:
                raise
            log.warning(
                "FFT detail filtering failed on %s (%s); retrying this operation on CPU.",
                tensor.device,
                err,
            )
            return self._filter(t_f32.cpu(), boost, radius_start).to(
                device=tensor.device, dtype=torch.float32
            )


def _shape_spectral_noise(
    xi: torch.Tensor,
    cutoff: float,
    mask_cache: dict[tuple[int, int, str, float], torch.Tensor],
) -> torch.Tensor:
    """High-pass shape SDE noise in 2D FFT space and normalize variance back to unit std.

    Suppresses low spatial frequencies (``radius <= cutoff``) so stochasticity adds fine
    skin/hair/fabric texture without shifting coarse pose, hands, or layout.

    The result always has unit std per channel, so any amplitude scaling (``s_noise``) must be
    applied by the caller *after* this function; scaling the input would be normalized away.
    """
    if cutoff <= 1e-4 or xi.ndim < 4 or xi.shape[-2] <= 2 or xi.shape[-1] <= 2:
        return xi

    h, w = xi.shape[-2], xi.shape[-1]

    def _run_hp(t: torch.Tensor) -> torch.Tensor:
        key = (h, w, str(t.device), round(cutoff, 4))
        hp_mask = mask_cache.get(key)
        if hp_mask is None:
            if len(mask_cache) >= _MAX_MASK_CACHE:
                mask_cache.pop(next(iter(mask_cache)))
            cy, cx = h // 2, w // 2
            yy = torch.arange(h, device=t.device, dtype=torch.float32).view(-1, 1) - cy
            xx = torch.arange(w, device=t.device, dtype=torch.float32).view(1, -1) - cx
            radius = torch.sqrt((yy / max(cy, 1)) ** 2 + (xx / max(cx, 1)) ** 2)
            hp_mask = torch.clamp((radius - cutoff) / _SOLVER_HP_RAMP, 0.0, 1.0)
            mask_cache[key] = hp_mask

        freq = torch.fft.fftshift(torch.fft.fft2(t, norm="ortho"), dim=(-2, -1))
        shaped = torch.fft.ifft2(torch.fft.ifftshift(freq * hp_mask, dim=(-2, -1)), norm="ortho").real
        hp_std = shaped.std(dim=(-2, -1), keepdim=True, correction=0).clamp(min=_STD_EPS)
        return shaped / hp_std

    t_f32 = xi if xi.dtype == torch.float32 else xi.float()
    try:
        out = _run_hp(t_f32)
    except RuntimeError as err:
        oom_cls = getattr(torch, "OutOfMemoryError", ())
        is_oom = (isinstance(err, oom_cls) if oom_cls else False) or "out of memory" in str(err).lower()
        if xi.device.type == "cpu" or is_oom:
            raise
        log.warning("Spectral noise shaping failed on %s (%s); falling back to CPU.", xi.device, err)
        out = _run_hp(t_f32.cpu()).to(device=xi.device, dtype=torch.float32)

    return out if out.dtype == xi.dtype else out.to(dtype=xi.dtype)


@torch.no_grad()
def sample_babul_spectral_sde(
    model: Any,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args: Optional[dict[str, Any]] = None,
    callback: Optional[Any] = None,
    disable: Optional[bool] = None,
    noise_sampler: Optional[Any] = None,
    eta: float = 0.35,
    solver_order: str = "2nd_order",
    spectral_cutoff: float = 0.25,
    eta_start: float = 0.85,
    eta_end: float = 0.15,
    s_noise: float = 1.00,
    is_flow: bool = False,
) -> torch.Tensor:
    """Single-eval-per-step 2nd-order multistep + frequency-shaped windowed SDE solver.

    Combines 2nd-order multistep curvature (Flow AB2 for CONST/Flow models, DPM-Solver++ 2M
    for EDM/EPS/V-Pred models) with variance-preserving windowed stochasticity whose low
    spatial frequencies can be locked via ``spectral_cutoff``.
    """
    extra_args = {} if extra_args is None else extra_args
    if noise_sampler is None:
        noise_sampler = k_diffusion_sampling.default_noise_sampler(x, seed=extra_args.get("seed"))

    s_in = x.new_ones([x.shape[0]])
    num_steps = max(len(sigmas) - 1, 0)
    old_denoised: Optional[torch.Tensor] = None
    mask_cache: dict[tuple[int, int, str, float], torch.Tensor] = {}

    for i in trange(num_steps, disable=disable):
        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]

        denoised = model(x, sigma_cur * s_in, **extra_args)
        if callback is not None:
            callback({
                "x": x,
                "i": i,
                "sigma": sigma_cur,
                "sigma_hat": sigma_cur,
                "denoised": denoised,
            })

        if sigma_next == 0:
            x = denoised
            break

        # 2nd-order variable-step multistep extrapolation (1 model eval/step)
        if solver_order == "2nd_order" and old_denoised is not None and i > 0:
            if is_flow:
                denom = (sigmas[i - 1] - sigma_cur).clamp(min=1e-5)
                kappa = ((sigma_cur - sigma_next) / (2.0 * denom)).clamp(0.0, _SOLVER_KAPPA_MAX)
            else:
                h_cur = torch.log(sigma_cur.clamp(min=_SIGMA_EPS) / sigma_next.clamp(min=_SIGMA_EPS)).clamp(min=_SIGMA_EPS)
                h_prev = torch.log(sigmas[i - 1].clamp(min=_SIGMA_EPS) / sigma_cur.clamp(min=_SIGMA_EPS)).clamp(min=_SIGMA_EPS)
                kappa = (h_cur / (2.0 * h_prev)).clamp(0.0, _SOLVER_KAPPA_MAX)
            denoised_eff = denoised + kappa * (denoised - old_denoised)
        else:
            denoised_eff = denoised

        # Windowed eta schedule: keeps initial composition and final detail cleanup clean
        rem = 1.0 - (i / max(num_steps - 1, 1))
        if eta <= 1e-5 or eta_start <= eta_end or rem > eta_start or rem <= eta_end:
            eta_t = 0.0
        else:
            ramp_in = min(1.0, (eta_start - rem) / _SOLVER_ETA_RAMP)
            ramp_out = min(1.0, (rem - eta_end) / _SOLVER_ETA_RAMP)
            eta_t = eta * ramp_in * ramp_out

        if is_flow:
            if eta_t > 1e-5:
                sigma_safe = sigma_cur.clamp(min=1e-5)
                eps_hat = (x - (1.0 - sigma_cur) * denoised_eff) / sigma_safe
                r_step = (sigma_next / sigma_safe).clamp(0.0, 1.0)
                alpha_t = (1.0 - r_step.pow(2.0 * eta_t)).clamp(0.0, _SOLVER_FLOW_ALPHA_MAX)
                xi = s_noise * _shape_spectral_noise(
                    noise_sampler(sigma_cur, sigma_next), spectral_cutoff, mask_cache
                )
                eps_next = torch.sqrt(1.0 - alpha_t) * eps_hat + torch.sqrt(alpha_t) * xi
                x = (1.0 - sigma_next) * denoised_eff + sigma_next * eps_next
            else:
                r_step = sigma_next / sigma_cur.clamp(min=1e-5)
                x = r_step * x + (1.0 - r_step) * denoised_eff
        else:
            if eta_t > 1e-5:
                sigma_down, sigma_up = k_diffusion_sampling.get_ancestral_step(
                    sigma_cur, sigma_next, eta=eta_t
                )
            else:
                sigma_down, sigma_up = sigma_next, sigma_next.new_zeros(())

            if sigma_down == 0:
                x = denoised_eff
            else:
                h_down = torch.log(sigma_cur.clamp(min=_SIGMA_EPS) / sigma_down.clamp(min=_SIGMA_EPS))
                x = (sigma_down / sigma_cur.clamp(min=_SIGMA_EPS)) * x - (-h_down).expm1() * denoised_eff
                if sigma_up > _SIGMA_EPS:
                    xi = s_noise * _shape_spectral_noise(
                        noise_sampler(sigma_cur, sigma_next), spectral_cutoff, mask_cache
                    )
                    x = x + xi * sigma_up

        old_denoised = denoised

    return x


def _lock_channel_mean(orig: torch.Tensor, modified: torch.Tensor) -> torch.Tensor:
    if orig.ndim < 4:
        return modified
    orig_mean = orig.mean(dim=(-2, -1), keepdim=True)
    new_mean = modified.mean(dim=(-2, -1), keepdim=True)
    return modified - new_mean + orig_mean


def _spatial_std(t: torch.Tensor) -> torch.Tensor:
    s = t.std(dim=(-2, -1), keepdim=True, correction=0) if t.ndim >= 4 else t.std(correction=0)
    return s.clamp(min=_STD_EPS)


# --------------------------------------------------------------------------- #
# Model patches
# --------------------------------------------------------------------------- #
class _SigmaShiftWrapper:
    """Detail-Daemon-like wrapper scaling model timestep/sigma during mid-steps."""

    def __init__(self, shift: float, tracker: _ScheduleTracker, prev_wrapper: Any) -> None:
        self.shift = shift
        self.tracker = tracker
        self.prev = prev_wrapper

    def __call__(self, apply_model: Any, params: dict[str, Any]) -> Any:
        t = params["timestep"]
        cur_sigma = float(t.float().mean().item())
        t_opts = params.get("c", {}).get("transformer_options", {})
        rem, is_last, _ = self.tracker.progress(cur_sigma, t_opts)

        if not is_last and _SHIFT_REM_MIN < rem < _SHIFT_REM_MAX:
            phase = (rem - _SHIFT_REM_MIN) / _SHIFT_REM_SPAN
            bell = math.sin(math.pi * phase) ** 2
            scale = max(_SHIFT_SCALE_MIN, min(_SHIFT_SCALE_MAX, 1.0 - self.shift * bell))
            params = dict(params)
            params["timestep"] = t * scale

            c = params.get("c")
            if isinstance(c, dict):
                c = dict(c)
                transformer_options = c.get("transformer_options")
                if isinstance(transformer_options, dict):
                    transformer_options = dict(transformer_options)
                    current_sigmas = transformer_options.get("sigmas")
                    if torch.is_tensor(current_sigmas):
                        transformer_options["sigmas"] = current_sigmas * scale
                    elif isinstance(current_sigmas, (int, float)):
                        transformer_options["sigmas"] = current_sigmas * scale
                    c["transformer_options"] = transformer_options
                params["c"] = c

        if self.prev is not None:
            return self.prev(apply_model, params)
        return apply_model(params["input"], params["timestep"], **params["c"])


class _BabulGuidance:
    """Post-CFG callable implementing ``turbo_cfg1`` and ``cfg_guided`` modes."""

    def __init__(
        self,
        mode: str,
        opts: dict[str, Any],
        seed: int,
        tracker: _ScheduleTracker,
        is_flow: bool,
        history_enabled: bool,
    ) -> None:
        self.mode = mode
        self.o = opts
        self.seed = int(seed) & _SEED_MASK_64
        self.tracker = tracker
        self.is_flow = is_flow
        self.history_ok = history_enabled
        self.bandpass = _BandPass()
        self.cur_x0: Optional[torch.Tensor] = None
        self.prev_x0: Optional[torch.Tensor] = None
        self.ema: Optional[torch.Tensor] = None
        self.prev_ema: Optional[torch.Tensor] = None
        self._last_idx: Optional[int] = None
        self._last_sigma: Optional[float] = None

    def _advance(self, step_idx: int, cur_sigma: float) -> bool:
        """Return True when this model call starts a new sampler step."""
        if step_idx >= 0:
            # A single-evaluation sampler visits every schedule index exactly once and in order.
            # Repeated or earlier indices indicate multi-eval steps or restarts; disable history.
            if self._last_idx is not None and step_idx <= self._last_idx and self.history_ok:
                self.history_ok = False
                log.warning(
                    "Sampler evaluates the model more than once per step or revisits earlier "
                    "steps; disabling history based features (turbo_lookahead, ema_beta)."
                )
            new = self._last_idx is None or step_idx != self._last_idx
            self._last_idx = step_idx
            return new
        new = self._last_sigma is None or abs(cur_sigma - self._last_sigma) > _SIGMA_EPS
        self._last_sigma = cur_sigma
        return new

    def _micro_noise(
        self,
        tensor: torch.Tensor,
        ref_std: torch.Tensor,
        rem: float,
        is_last: bool,
        amount: float,
        cur_sigma: float,
    ) -> torch.Tensor:
        if amount <= 1e-5 or is_last or not (_NOISE_REM_MIN < rem < _NOISE_REM_MAX):
            return tensor
        envelope = math.sin(math.pi * (rem - _NOISE_REM_MIN) / _NOISE_REM_SPAN)
        step_seed = (self.seed ^ int(round(cur_sigma * _MICRO_NOISE_SIGMA_SCALE))) & _RNG_SEED_MASK_31
        gen = torch.Generator(device="cpu").manual_seed(step_seed)
        eps = torch.randn(tuple(tensor.shape), generator=gen, dtype=torch.float32).to(tensor.device)
        if eps.ndim >= 4:
            eps = eps - eps.mean(dim=(-2, -1), keepdim=True)
        return tensor + eps * (amount * envelope * _NOISE_AMP_SCALE) * ref_std

    @staticmethod
    def _finish(denoised: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(out).all():
            log.warning("Non-finite values detected in post-CFG output; falling back to vanilla denoised.")
            return denoised
        return out if out.dtype == denoised.dtype else out.to(dtype=denoised.dtype)

    def __call__(self, args: dict[str, Any]) -> torch.Tensor:
        denoised = args["denoised"]
        cur_sigma = float(args["sigma"].float().mean().item())
        t_opts = args.get("model_options", {}).get("transformer_options", {})
        rem, is_last, step_idx = self.tracker.progress(cur_sigma, t_opts)
        new_step = self._advance(step_idx, cur_sigma)

        if self.mode == "turbo_cfg1":
            return self._turbo(denoised, rem, is_last, new_step, cur_sigma)
        return self._cfg_guided(args, denoised, rem, is_last, new_step, cur_sigma)

    def _turbo(
        self, denoised: torch.Tensor, rem: float, is_last: bool, new_step: bool, cur_sigma: float
    ) -> torch.Tensor:
        o = self.o
        fft_boost = o.get("turbo_fft_boost", 1.06)
        lookahead = o.get("turbo_lookahead", 0.08)
        active_max = o.get("active_sigma_max", 0.95)
        noise = o.get("micro_noise", 0.05)

        if abs(fft_boost - 1.0) <= _EPS and abs(lookahead) <= _EPS and noise <= 1e-5:
            return denoised

        d = denoised if denoised.dtype == torch.float32 else denoised.float()

        use_history = self.history_ok and abs(lookahead) > _EPS
        if use_history:
            if self.cur_x0 is None or self.cur_x0.shape != d.shape:
                self.prev_x0 = None
            elif new_step:
                self.prev_x0 = self.cur_x0
            if not is_last:
                self.cur_x0 = d.detach().clone()

        if rem > active_max or rem <= _TURBO_MIN_REM:
            return denoised

        env = (
            min(1.0, (active_max - rem) / _TURBO_RAMP_IN_WIDTH)
            * min(1.0, rem / _TURBO_RAMP_OUT_WIDTH)
        )
        work = d

        if abs(fft_boost - 1.0) > _EPS:
            work = self.bandpass.boost(work, 1.0 + (fft_boost - 1.0) * env, 0.30)
            work = _lock_channel_mean(d, work)

        if noise > 1e-5:
            work = self._micro_noise(work, _spatial_std(d), rem, is_last, noise, cur_sigma)

        if use_history and self.prev_x0 is not None:
            work = work + (lookahead * env) * (d - self.prev_x0)

        return self._finish(denoised, work)

    def _cfg_guided(
        self,
        args: dict[str, Any],
        denoised: torch.Tensor,
        rem: float,
        is_last: bool,
        new_step: bool,
        cur_sigma: float,
    ) -> torch.Tensor:
        o = self.o
        s = args["cond_scale"]
        if abs(s) < 1e-5:
            return denoised

        detail_boost = o.get("fft_detail_boost", 1.15)
        noise = o.get("micro_noise", 0.0)
        env = (
            min(1.0, max(0.0, (_CFG_FFT_START_REM - rem) / _CFG_FFT_RAMP_IN))
            * min(1.0, max(0.0, rem / _CFG_FFT_RAMP_OUT))
        )

        if abs(s - 1.0) < 1e-5:
            if (abs(detail_boost - 1.0) <= _EPS or env <= 0.0) and noise <= 1e-5:
                return denoised
            d = denoised if denoised.dtype == torch.float32 else denoised.float()
            work = self.bandpass.boost(d, 1.0 + (detail_boost - 1.0) * env, 0.30)
            work = _lock_channel_mean(d, work)
            if noise > 1e-5:
                work = self._micro_noise(work, _spatial_std(d), rem, is_last, noise, cur_sigma)
            return self._finish(denoised, work)

        ols_alpha = o.get("ols_alpha", 0.50)
        ema_beta = o.get("ema_beta", 0.20)
        eta = o.get("orthogonal_eta", 0.50)
        rms_ratio = o.get("rms_ratio", 1.50)
        rescale_phi = o.get("rescale_phi", 0.35)

        c = args["cond_denoised"].float()
        u = args["uncond_denoised"].float()
        global_dims = tuple(range(1, c.ndim))
        norm_dims = tuple(range(2, c.ndim)) if (self.is_flow and c.ndim >= 4) else global_dims

        if ols_alpha > 0.0:
            x_in = args["input"].float()
            n_c = x_in - c
            n_u = x_in - u
            dot = (n_c * n_u).sum(dim=norm_dims, keepdim=True)
            norm_sq = (n_u * n_u).sum(dim=norm_dims, keepdim=True) + _NORM_EPS
            alpha_opt = torch.clamp(dot / norm_sq, min=_OLS_ALPHA_MIN, max=_OLS_ALPHA_MAX)
            alpha = (1.0 - ols_alpha) + ols_alpha * alpha_opt
            u_eff = x_in - alpha * n_u
        else:
            u_eff = u

        diff = c - u_eff

        eff_beta = ema_beta * min(1.0, max(0.0, (rem - _CFG_EMA_END_REM) / _CFG_EMA_RAMP_SPAN))
        if self.history_ok and eff_beta > _EPS:
            if self.ema is None or self.ema.shape != diff.shape:
                self.ema = diff.detach().clone()
                self.prev_ema = self.ema
            else:
                if new_step:
                    self.prev_ema = self.ema
                self.ema = (1.0 - eff_beta) * diff + eff_beta * self.prev_ema
            diff_fb = self.ema
        else:
            diff_fb = diff

        if abs(eta - 1.0) > 1e-5:
            c_unit = c / (torch.linalg.vector_norm(c, dim=global_dims, keepdim=True) + _NORM_EPS)
            parallel = (diff_fb * c_unit).sum(dim=global_dims, keepdim=True) * c_unit
            diff_proj = (diff_fb - parallel) + eta * parallel
        else:
            diff_proj = diff_fb

        diff_proj = self.bandpass.boost(diff_proj, 1.0 + (detail_boost - 1.0) * env, 0.20)

        if rms_ratio > 0.0:
            c_rms = torch.sqrt(torch.mean(c * c, dim=norm_dims, keepdim=True) + _NORM_EPS).clamp(min=_EPS)
            d_rms = torch.sqrt(torch.mean(diff_proj * diff_proj, dim=norm_dims, keepdim=True) + _NORM_EPS)
            diff_proj = diff_proj * torch.minimum(
                torch.ones_like(d_rms), rms_ratio * c_rms / (d_rms + _NORM_EPS)
            )

        out = u_eff + s * diff_proj

        if noise > 1e-5:
            out = self._micro_noise(
                out, c.std(dim=norm_dims, keepdim=True, correction=0).clamp(min=_STD_EPS),
                rem, is_last, noise, cur_sigma,
            )

        if rescale_phi > 0.0:
            ro_pos = c.std(dim=norm_dims, keepdim=True, correction=0).clamp(min=_STD_EPS)
            ro_cfg = out.std(dim=norm_dims, keepdim=True, correction=0).clamp(min=_STD_EPS)
            ratio = torch.clamp(ro_pos / ro_cfg, min=_RESCALE_RATIO_MIN, max=_RESCALE_RATIO_MAX)
            mu = out.mean(dim=norm_dims, keepdim=True)
            rescaled = (out - mu) * ratio + mu
            out = rescale_phi * rescaled + (1.0 - rescale_phi) * out

        return self._finish(denoised, out)


def _parse_combo(value: Any, key: str, default: str) -> tuple[str, dict[str, Any]]:
    """Parse DynamicCombo value into ``(selected_key, options_dict)``."""
    if value is None:
        return default, {}
    if isinstance(value, str):
        return value, {}
    if not isinstance(value, dict):
        raise ValueError(f"BABUL KSampler: '{key}' must be a DynamicCombo mapping or mode string.")
    selected = value.get(key, default)
    if not isinstance(selected, str):
        raise ValueError(f"BABUL KSampler: '{key}' mode must be a string.")
    return selected, value


def _validate_sampler_inputs(
    model: Any,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    positive: Any,
    negative: Any,
    latent_image: Any,
    denoise: float,
) -> tuple[int, float]:
    """Validate sampler inputs early and return normalized ``(seed_64bit, denoise_clamped)``."""
    if model is None:
        raise ValueError("BABUL KSampler: 'model' input cannot be None.")
    if positive is None or negative is None:
        raise ValueError("BABUL KSampler: 'positive' and 'negative' conditioning inputs are required.")
    if not isinstance(latent_image, dict) or "samples" not in latent_image:
        raise ValueError("BABUL KSampler: 'latent_image' must be a latent dict containing 'samples'.")

    samples = latent_image["samples"]
    if not torch.is_tensor(samples) or samples.ndim < 3 or samples.shape[0] == 0:
        raise ValueError("BABUL KSampler: 'latent_image[\"samples\"]' must be a non-empty tensor.")

    if int(steps) < 1:
        raise ValueError(f"BABUL KSampler: 'steps' must be >= 1, got {steps}.")
    if not math.isfinite(float(cfg)) or float(cfg) < 0.0:
        raise ValueError(f"BABUL KSampler: 'cfg' must be finite and >= 0.0, got {cfg}.")
    if sampler_name not in comfy.samplers.KSampler.SAMPLERS:
        raise ValueError(f"BABUL KSampler: unknown sampler_name '{sampler_name}'.")
    if scheduler not in comfy.samplers.KSampler.SCHEDULERS:
        raise ValueError(f"BABUL KSampler: unknown scheduler '{scheduler}'.")

    denoise_f = float(denoise)
    if not math.isfinite(denoise_f):
        raise ValueError(f"BABUL KSampler: 'denoise' must be finite, got {denoise}.")
    denoise_clamped = max(0.0, min(1.0, denoise_f))
    if denoise_clamped != denoise_f:
        log.warning("denoise=%s clamped to [0.0, 1.0] -> %s.", denoise, denoise_clamped)

    seed_u64 = int(seed) & _SEED_MASK_64
    return seed_u64, denoise_clamped


def _validate_widget_inputs(**kwargs: Any) -> Union[bool, str]:
    """Shared V3 validate_inputs logic for literal/unlinked sampler widgets."""
    if "steps" in kwargs and int(kwargs["steps"]) < 1:
        return "steps must be at least 1"
    if "cfg" in kwargs and (not math.isfinite(float(kwargs["cfg"])) or float(kwargs["cfg"]) < 0.0):
        return "cfg must be a finite number >= 0.0"
    if "denoise" in kwargs:
        d = float(kwargs["denoise"])
        if not math.isfinite(d) or not (0.0 <= d <= 1.0):
            return "denoise must be between 0.0 and 1.0"
    if "sampler_name" in kwargs and kwargs["sampler_name"] not in comfy.samplers.KSampler.SAMPLERS:
        return f"Invalid sampler_name: {kwargs['sampler_name']}"
    if "scheduler" in kwargs and kwargs["scheduler"] not in comfy.samplers.KSampler.SCHEDULERS:
        return f"Invalid scheduler: {kwargs['scheduler']}"
    if "babul_math" in kwargs:
        try:
            mode, _ = _parse_combo(kwargs["babul_math"], "babul_math", "off")
        except (TypeError, ValueError) as exc:
            return str(exc)
        if mode not in ("off", "turbo_cfg1", "cfg_guided"):
            return f"Invalid babul_math mode: {mode}"
    if "custom_solver" in kwargs:
        try:
            solver_mode, _ = _parse_combo(kwargs["custom_solver"], "custom_solver", "use_sampler_name")
        except (TypeError, ValueError) as exc:
            return str(exc)
        if solver_mode not in ("use_sampler_name", "babul_spectral_sde"):
            return f"Invalid custom_solver mode: {solver_mode}"
    return True


def _is_flow_model_sampling(model_sampling: Any) -> bool:
    """Identify ComfyUI flow samplers, including Flux and Cosmos RFlow."""
    if model_sampling is None:
        return False

    flow_types = tuple(
        sampling_type
        for sampling_type in (
            getattr(comfy.model_sampling, "CONST", None),
            getattr(comfy.model_sampling, "ModelSamplingDiscreteFlow", None),
            getattr(comfy.model_sampling, "ModelSamplingFlux", None),
            getattr(comfy.model_sampling, "ModelSamplingCosmosRFlow", None),
        )
        if isinstance(sampling_type, type)
    )
    if flow_types and isinstance(model_sampling, flow_types):
        return True

    class_name = type(model_sampling).__name__.lower()
    return any(token in class_name for token in ("flow", "rflow", "flux"))


def _patch_babul_math(model: Any, babul_math: Any, seed: int, cfg: float, sampler_name: str) -> Any:
    mode, opts = _parse_combo(babul_math, "babul_math", "off")
    if mode == "off":
        return model
    if mode not in ("turbo_cfg1", "cfg_guided"):
        log.warning("Unknown babul_math mode %r; sampling unpatched.", mode)
        return model

    model_sampling = model.get_model_object("model_sampling")
    is_flow = _is_flow_model_sampling(model_sampling)
    raw_smax = getattr(model_sampling, "sigma_max", 1.0)
    sigma_max = float(raw_smax.item() if torch.is_tensor(raw_smax) else raw_smax)

    history_enabled = sampler_name not in _MULTI_EVAL_SAMPLERS
    tracker = _ScheduleTracker(is_flow, sigma_max, use_schedule=sampler_name not in _SCHEDULE_FREE_SAMPLERS)

    cfg_is_one = abs(cfg - 1.0) < 1e-5
    if not history_enabled:
        log.info(
            "Sampler '%s' evaluates the model several times per step: turbo_lookahead and "
            "ema_beta are disabled (all other features stay active).",
            sampler_name,
        )
    if mode == "turbo_cfg1" and not cfg_is_one:
        log.info("turbo_cfg1 is active with cfg=%s (cfg_guided is recommended for CFG>1 models).", cfg)

    m = model.clone()

    if mode == "cfg_guided":
        if cfg_is_one:
            log.warning(
                "cfg_guided with cfg=1.0: ComfyUI skips the uncond pass, so only the FFT "
                "detail boost is active (OLS/EMA/orthogonal/RMS/rescale need cfg != 1)."
            )
        if m.model_options.get("sampler_post_cfg_function") or "sampler_cfg_function" in m.model_options:
            log.warning(
                "cfg_guided recomputes the CFG result and overrides CFG patches applied "
                "upstream (PerpNeg, CFGNorm, SLG, ...). Remove them or use 'off'."
            )

    shift = opts.get("detail_sigma_shift", 0.0)
    if abs(shift) > 1e-5:
        prev = m.model_options.get("model_function_wrapper")
        m.set_model_unet_function_wrapper(_SigmaShiftWrapper(shift, tracker, prev))

    m.set_model_sampler_post_cfg_function(
        _BabulGuidance(mode, opts, seed, tracker, is_flow, history_enabled)
    )
    return m


# --------------------------------------------------------------------------- #
# Shared schema & execution helpers
# --------------------------------------------------------------------------- #
def _babul_math_input() -> io.DynamicCombo.Input:
    return io.DynamicCombo.Input(
        "babul_math",
        options=[
            io.DynamicCombo.Option("off", []),
            io.DynamicCombo.Option("turbo_cfg1", [
                io.Float.Input(
                    "turbo_fft_boost", default=1.06, min=0.90, max=1.30, step=0.01,
                    tooltip="Band-Pass 2D FFT high-frequency detail boost in latent space (1.00 = neutral).",
                ),
                io.Float.Input(
                    "turbo_lookahead", default=0.08, min=-0.20, max=0.30, step=0.02,
                    tooltip="x0 trajectory extrapolation using consecutive step differences (0.00 = neutral). "
                            "Disabled automatically for multi-evaluation samplers (heun, dpm_2, ...).",
                ),
                io.Float.Input(
                    "active_sigma_max", default=0.95, min=0.20, max=1.00, step=0.05,
                    tooltip="Upper progress threshold where corrections begin (0.90-1.00 recommended for crisp text & details).",
                ),
                io.Float.Input(
                    "micro_noise", default=0.05, min=0.00, max=0.30, step=0.01,
                    tooltip="Deterministic mid-step texture entropy; automatically disabled on the final step (0.00 = neutral).",
                ),
                io.Float.Input(
                    "detail_sigma_shift", default=0.05, min=-0.20, max=0.20, step=0.01,
                    tooltip="Detail Daemon style shift: slightly scales model sigma and effective step amplitude in mid-steps (0.00 = neutral).",
                ),
            ]),
            io.DynamicCombo.Option("cfg_guided", [
                io.Float.Input(
                    "ols_alpha", default=0.50, min=0.0, max=1.0, step=0.05,
                    tooltip="Least-squares (OLS) uncond scaling computed in noise/velocity space (0.0 = neutral).",
                ),
                io.Float.Input(
                    "ema_beta", default=0.20, min=0.0, max=0.80, step=0.05,
                    tooltip="Step-windowed EMA of the guidance difference; linearly tapers from 25% to 5% remaining steps "
                            "and disables below 5% (0.0 = neutral). Disabled for multi-evaluation samplers.",
                ),
                io.Float.Input(
                    "orthogonal_eta", default=0.50, min=0.0, max=1.0, step=0.05,
                    tooltip="Dampens parallel guidance component to prevent oversaturation and color burn (1.0 = neutral).",
                ),
                io.Float.Input(
                    "fft_detail_boost", default=1.15, min=0.80, max=1.60, step=0.05,
                    tooltip="Band-Pass 2D FFT boost applied to the guidance difference vector; fades in/out at the start/end (1.0 = neutral).",
                ),
                io.Float.Input(
                    "rms_ratio", default=1.50, min=0.0, max=5.0, step=0.10,
                    tooltip="Post-FFT relative RMS norm cap; channel-wise for Flow models, global for EPS/V-Pred (0.0 = neutral).",
                ),
                io.Float.Input(
                    "rescale_phi", default=0.35, min=0.0, max=1.0, step=0.05,
                    tooltip="Mean-preserving std matching against the cond prediction in denoised/x0 space (0.0 = neutral).",
                ),
                io.Float.Input(
                    "micro_noise", default=0.00, min=0.00, max=0.30, step=0.01,
                    tooltip="Deterministic mid-step texture entropy applied before the std matching (0.0 = neutral).",
                ),
                io.Float.Input(
                    "detail_sigma_shift", default=0.00, min=-0.20, max=0.20, step=0.01,
                    tooltip="Detail Daemon style shift: slightly scales model sigma and effective step amplitude in mid-steps (0.00 = neutral).",
                ),
            ]),
        ],
    )


def _custom_solver_input() -> io.DynamicCombo.Input:
    return io.DynamicCombo.Input(
        "custom_solver",
        options=[
            io.DynamicCombo.Option("use_sampler_name", []),
            io.DynamicCombo.Option("babul_spectral_sde", [
                io.Combo.Input(
                    "solver_order", options=["2nd_order", "1st_order"], default="2nd_order",
                    tooltip="Multistep solver order (only 1 model evaluation per step; 3x faster than seeds_3).",
                ),
                io.Float.Input(
                    "eta", default=0.35, min=0.00, max=1.50, step=0.05,
                    tooltip="Stochasticity strength inside the active window (0.0 = deterministic ODE, 0.35 = organic texture).",
                ),
                io.Float.Input(
                    "spectral_cutoff", default=0.25, min=0.00, max=0.60, step=0.05,
                    tooltip="Locks low spatial frequencies up to this radius so SDE noise adds pores/hair/fabric without shifting pose or layout (0.0 = white noise).",
                ),
                io.Float.Input(
                    "eta_start", default=0.85, min=0.10, max=1.00, step=0.05,
                    tooltip="Remaining progress below which stochasticity turns on (preserves initial layout above this threshold).",
                ),
                io.Float.Input(
                    "eta_end", default=0.15, min=0.00, max=0.90, step=0.05,
                    tooltip="Remaining progress below which eta returns to 0.0 (deterministic final detail cleanup).",
                ),
                io.Float.Input(
                    "s_noise", default=1.00, min=0.80, max=1.20, step=0.02,
                    tooltip="Fresh noise amplitude multiplier.",
                ),
            ]),
        ],
    )


def _sampler_inputs(with_mask: bool) -> list[Any]:
    """Input list shared by both sampler nodes (order matters for saved workflows)."""
    inputs: list[Any] = [
        io.Model.Input("model"),
        io.Int.Input("seed", default=0, min=0, max=_SEED_MASK_64, control_after_generate=True),
        io.Int.Input("steps", default=12, min=1, max=10000),
        io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
        io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS, default="euler"),
        io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS, default="simple"),
        io.Conditioning.Input("positive"),
        io.Conditioning.Input("negative"),
        io.Latent.Input("latent_image"),
    ]
    if with_mask:
        inputs += [
            io.Mask.Input(
                "mask", optional=True,
                tooltip="Optional latent denoise mask (white=1.0 edits masked area, black=0.0 preserves original latent).",
            ),
            io.Boolean.Input(
                "invert_mask", default=False, optional=True,
                tooltip="Invert the connected mask so everything outside the white region is denoised instead "
                        "(shown only while a mask is connected).",
            ),
        ]
    inputs += [
        io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
        _babul_math_input(),
        _custom_solver_input(),
    ]
    return inputs


def _fix_empty_latent_channels(model: Any, latent_image: dict[str, Any]) -> torch.Tensor:
    """Mirror stock ``common_ksampler``: forward latent downscale ratios when supported."""
    kwargs = {k: latent_image.get(k) for k in _LATENT_RATIO_KEYS if k in _FIX_EMPTY_PARAMS}
    return comfy.sample.fix_empty_latent_channels(model, latent_image["samples"], **kwargs)


def _without_ratio_keys(latent_image: dict[str, Any]) -> dict[str, Any]:
    """Shallow-copy a latent dict without the transient ratio keys."""
    out = latent_image.copy()
    for key in _LATENT_RATIO_KEYS:
        out.pop(key, None)
    return out


def _run_custom_spectral_solver(
    patched_model: Any,
    seed_u64: int,
    steps: int,
    cfg: float,
    scheduler: str,
    positive: Any,
    negative: Any,
    latent_image: dict[str, Any],
    denoise: float,
    solver_opts: dict[str, Any],
) -> dict[str, Any]:
    if denoise <= 0.0:
        return _without_ratio_keys(latent_image)

    model_sampling = patched_model.get_model_object("model_sampling")
    is_flow = _is_flow_model_sampling(model_sampling)

    if denoise > 0.9999:
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, steps).cpu()
    else:
        total_steps = max(steps, int(steps / denoise))
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, total_steps).cpu()
        sigmas = sigmas[-(steps + 1):]

    if sigmas.numel() < 2:
        return _without_ratio_keys(latent_image)

    latent_samples = _fix_empty_latent_channels(patched_model, latent_image)
    batch_inds = latent_image.get("batch_index", None)
    noise = comfy.sample.prepare_noise(latent_samples, seed_u64, batch_inds)
    noise_mask = latent_image.get("noise_mask", None)
    callback = latent_preview.prepare_callback(patched_model, sigmas.shape[-1] - 1)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

    sampler_obj = comfy.samplers.KSAMPLER(
        sample_babul_spectral_sde,
        extra_options={
            "eta": float(solver_opts.get("eta", 0.35)),
            "solver_order": str(solver_opts.get("solver_order", "2nd_order")),
            "spectral_cutoff": float(solver_opts.get("spectral_cutoff", 0.25)),
            "eta_start": float(solver_opts.get("eta_start", 0.85)),
            "eta_end": float(solver_opts.get("eta_end", 0.15)),
            "s_noise": float(solver_opts.get("s_noise", 1.00)),
            "is_flow": is_flow,
        },
    )

    samples = comfy.sample.sample_custom(
        patched_model,
        noise,
        cfg,
        sampler_obj,
        sigmas,
        positive,
        negative,
        latent_samples,
        noise_mask=noise_mask,
        callback=callback,
        disable_pbar=disable_pbar,
        seed=seed_u64,
    )
    out = _without_ratio_keys(latent_image)
    out["samples"] = samples
    return out


def _run_sampler(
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
    custom_solver: Any = None,
) -> dict[str, Any]:
    seed_u64, denoise_clamped = _validate_sampler_inputs(
        model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise
    )
    solver_mode, solver_opts = _parse_combo(custom_solver, "custom_solver", "use_sampler_name")
    if solver_mode not in ("use_sampler_name", "babul_spectral_sde"):
        log.warning("Unknown custom_solver %r; falling back to sampler_name.", solver_mode)
        solver_mode = "use_sampler_name"

    effective_sampler = "babul_spectral_sde" if solver_mode == "babul_spectral_sde" else sampler_name
    patched = _patch_babul_math(model, babul_math, seed_u64, cfg, effective_sampler)

    if solver_mode == "babul_spectral_sde":
        out = _run_custom_spectral_solver(
            patched, seed_u64, steps, cfg, scheduler,
            positive, negative, latent_image, denoise_clamped, solver_opts,
        )
    else:
        out = nodes.common_ksampler(
            patched, seed_u64, steps, cfg, sampler_name, scheduler,
            positive, negative, latent_image, denoise=denoise_clamped,
        )[0]

    out_samples = out.get("samples") if isinstance(out, dict) else None
    if torch.is_tensor(out_samples):
        if not torch.isfinite(out_samples).all():
            log.warning("Output latent contains NaN or Inf values.")
        elif out_samples.numel() > 1 and float(out_samples.float().std(correction=0).item()) < _STD_EPS:
            log.warning("Output latent has near-zero variance (possible empty/flat result).")

    return out


# --------------------------------------------------------------------------- #
# Nodes: samplers
# --------------------------------------------------------------------------- #
class BabulKSampler(io.ComfyNode):
    """ComfyUI V3 KSampler with optional custom Spectral Flow/RES-SDE solver & detail math."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL KSampler."""
        return io.Schema(
            node_id="BabulKSampler",
            display_name="BABUL KSampler",
            category=CATEGORY_SAMPLING,
            description=(
                "Enhanced ComfyUI V3 KSampler featuring optional custom 1x-speed Spectral Flow/RES-SDE solver "
                "and post-CFG detail math (Band-Pass 2D FFT, OLS, EMA, orthogonal CFG, x0-space std matching). "
                "Defaults ('off' + 'use_sampler_name') behave identically to the stock KSampler."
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
        babul_math: Any,
        custom_solver: Any = None,
    ) -> io.NodeOutput:
        """Run sampling with optional BABUL solver and guidance patches."""
        out = _run_sampler(
            model, seed, steps, cfg, sampler_name, scheduler,
            positive, negative, latent_image, denoise, babul_math, custom_solver,
        )
        return io.NodeOutput(out)


class BabulKSamplerMask(io.ComfyNode):
    """ComfyUI V3 KSampler with optional latent inpainting mask, dynamic invert toggle, and custom solver."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL KSampler (Mask)."""
        return io.Schema(
            node_id="BabulKSamplerMask",
            display_name="BABUL KSampler (Mask)",
            category=CATEGORY_SAMPLING,
            description=(
                "BABUL KSampler with optional latent inpainting mask support and custom Spectral Flow/RES-SDE solver. "
                "Denoises only the masked area (white=1.0) and preserves the rest untouched; "
                "invert_mask is shown only while a mask is connected."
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
        if not isinstance(latent_image, dict) or "samples" not in latent_image:
            raise ValueError("BABUL KSampler (Mask): 'latent_image' must contain 'samples'.")
        if mask is None:
            return latent_image
        if not torch.is_tensor(mask) or mask.ndim < 2 or mask.ndim > 5 or mask.numel() == 0:
            raise ValueError(
                "BABUL KSampler (Mask): 'mask' must be a non-empty 2D-5D tensor."
            )

        samples = latent_image["samples"]
        if not torch.is_tensor(samples) or samples.ndim not in (4, 5):
            raise ValueError(
                "BABUL KSampler (Mask): latent samples must be a 4D image or 5D video tensor."
            )

        m = mask if mask.dtype == torch.float32 else mask.float()
        if not torch.isfinite(m).all():
            raise ValueError("BABUL KSampler (Mask): 'mask' contains NaN or Inf values.")

        if samples.ndim == 5:
            batch_size = samples.shape[0]
            if m.ndim == 2:
                m = m.unsqueeze(0).unsqueeze(0).unsqueeze(0)
            elif m.ndim == 3:
                if m.shape[0] == batch_size:
                    m = m.unsqueeze(1).unsqueeze(2)
                else:
                    m = m.unsqueeze(0).unsqueeze(0)
            elif m.ndim == 4:
                if m.shape[-1] == 1 and m.shape[1] != 1:
                    m = m.permute(0, 3, 1, 2).unsqueeze(2)
                elif batch_size == 1 and m.shape[0] > 1 and m.shape[1] == 1:
                    m = m.permute(1, 0, 2, 3).unsqueeze(0)
                elif m.shape[0] == batch_size and m.shape[1] == 1:
                    m = m.unsqueeze(2)
                elif m.shape[0] == 1 and m.shape[1] == 1:
                    m = m.unsqueeze(2)
                elif m.shape[0] != batch_size and m.shape[1] == 1:
                    raise ValueError(
                        "BABUL KSampler (Mask): [T,1,H,W] per-frame masks require "
                        "a single-video batch; use [B,T,H,W] for batched video."
                    )
                else:
                    m = m.unsqueeze(1)
            else:
                if m.shape[1] != 1:
                    raise ValueError(
                        "BABUL KSampler (Mask): 5D video masks must have one channel "
                        "in [B,1,T,H,W] layout."
                    )
        else:
            if m.ndim == 2:
                m = m.unsqueeze(0).unsqueeze(0)
            elif m.ndim == 3:
                m = m.unsqueeze(1)
            elif m.ndim == 4:
                if m.shape[-1] in (1, 3, 4) and m.shape[1] not in (1, 3, 4):
                    m = m.permute(0, 3, 1, 2)
                if m.shape[1] != 1:
                    m = m[:, :1, :, :]
            else:
                raise ValueError(
                    "BABUL KSampler (Mask): image latents accept 2D, 3D, or 4D masks."
                )

        m = m.clamp(0.0, 1.0)
        if invert_mask:
            m = 1.0 - m

        latent = latent_image.copy()
        latent["noise_mask"] = m
        return latent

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
    ) -> io.NodeOutput:
        """Prepare optional latent mask and run BABUL sampling."""
        latent = cls._prepare_latent_with_mask(latent_image, mask, bool(invert_mask))
        out = _run_sampler(
            model, seed, steps, cfg, sampler_name, scheduler,
            positive, negative, latent, denoise, babul_math, custom_solver,
        )
        return io.NodeOutput(out)


# --------------------------------------------------------------------------- #
# Node: white balance + OKLab vibrance / saturation
# --------------------------------------------------------------------------- #
class BabulWhiteBalance(io.ComfyNode):
    """Bradford LMS white balance + perceptual OKLab vibrance and saturation node."""

    _D65_XY = (0.3127, 0.3290)

    _SRGB_TO_XYZ = (
        (0.4124564, 0.3575761, 0.1804375),
        (0.2126729, 0.7151522, 0.0721750),
        (0.0193339, 0.1191920, 0.9503041),
    )
    _BRADFORD = (
        (0.8951000, 0.2664000, -0.1614000),
        (-0.7502000, 1.7135000, 0.0367000),
        (0.0389000, -0.0685000, 1.0296000),
    )
    _LIN_TO_OKLMS = (
        (0.4122214708, 0.5363325363, 0.0514459929),
        (0.2119034982, 0.6806995451, 0.1073969566),
        (0.0883024619, 0.2817188376, 0.6299787005),
    )
    _OKLMS_TO_LIN = (
        (4.0767416621, -3.3077115913, 0.2309699292),
        (-1.2684380046, 2.6097574011, -0.3413193965),
        (-0.0041960863, -0.7034186147, 1.7076147010),
    )
    _OKLMS_TO_LAB = (
        (0.2104542553, 0.7936177850, -0.0040720468),
        (1.9779984951, -2.4285922050, 0.4505937099),
        (0.0259040371, 0.7827717662, -0.8086757660),
    )
    _LAB_TO_OKLMS = (
        (1.0000000000, 0.3963377774, 0.2158037573),
        (1.0000000000, -0.1055613458, -0.0638541728),
        (1.0000000000, -0.0894841775, -1.2914855480),
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL White Balance."""
        return io.Schema(
            node_id="BabulWhiteBalance",
            display_name="BABUL White Balance",
            category=CATEGORY_IMAGE,
            description=(
                "Bradford LMS white balance + perceptual OKLab vibrance & saturation with Gaussian "
                "skin-tone protection and chroma-compressing gamut mapping. Connect after VAE Decode."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Float.Input(
                    "temperature", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip="Mired-linear color temperature relative to D65 (-100 = cool blue daylight, +100 = warm golden tungsten, 0 = neutral).",
                ),
                io.Float.Input(
                    "tint", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip="Perpendicular CIE 1960 Duv tint (-100 = green, +100 = magenta, 0 = neutral).",
                ),
                io.Float.Input(
                    "vibrance", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip="OKLab low-chroma priority vibrance with shadow noise guard and skin-tone protection (0 = neutral).",
                ),
                io.Float.Input(
                    "saturation", default=0.0, min=-100.0, max=100.0, step=1.0,
                    tooltip="Perceptual OKLab saturation with gamut mapping (-100 = perceptual B&W, 0 = neutral).",
                ),
                io.Float.Input(
                    "skin_protection", default=0.75, min=0.00, max=1.00, step=0.05,
                    tooltip="Attenuates positive vibrance boost across natural human skin hues in OKLab space.",
                ),
                io.Float.Input(
                    "preserve_luminance", default=0.75, min=0.00, max=1.00, step=0.05,
                    tooltip="Preserves original Rec.709 linear luminance during white balance adaptation.",
                ),
                io.Float.Input(
                    "highlight_protection", default=0.80, min=0.00, max=1.00, step=0.05,
                    tooltip="Soft shoulder above 0.85 linear that rolls white-balance overshoot into [0, 1] "
                            "instead of hard-clipping (0 = hard clip; neutral white shifts only when temperature/tint != 0).",
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip="Optional mask to apply color grading selectively (white=1.0 affected, black=0.0 preserved).",
                ),
                io.Boolean.Input(
                    "invert_mask", default=False, optional=True,
                    tooltip="Invert the connected mask (shown only while a mask is connected).",
                ),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def validate_inputs(cls, **kwargs: Any) -> Union[bool, str]:
        """Validate numeric ranges before queuing."""
        for k, lo, hi in (
            ("temperature", -100.0, 100.0),
            ("tint", -100.0, 100.0),
            ("vibrance", -100.0, 100.0),
            ("saturation", -100.0, 100.0),
            ("skin_protection", 0.0, 1.0),
            ("preserve_luminance", 0.0, 1.0),
            ("highlight_protection", 0.0, 1.0),
        ):
            if k in kwargs:
                v = float(kwargs[k])
                if not math.isfinite(v) or not (lo <= v <= hi):
                    return f"{k} must be between {lo} and {hi}"
        return True

    @staticmethod
    def _cct_to_xy(T: float) -> tuple[float, float]:
        T = max(_CCT_MIN, min(_CCT_MAX, T))
        if T <= 4000.0:
            x = -0.2661239e9 / (T ** 3) - 0.2343589e6 / (T ** 2) + 0.8776956e3 / T + 0.179910
        else:
            x = -3.0258469e9 / (T ** 3) + 2.1070379e6 / (T ** 2) + 0.2226347e3 / T + 0.240390

        if T <= 2222.0:
            y = -1.1063814 * (x ** 3) - 1.34811020 * (x ** 2) + 2.18555832 * x - 0.20219683
        elif T <= 4000.0:
            y = -0.9549476 * (x ** 3) - 1.37418593 * (x ** 2) + 2.09137015 * x - 0.16748867
        else:
            y = 3.0817580 * (x ** 3) - 5.87338670 * (x ** 2) + 3.75112997 * x - 0.37001483
        return x, y

    @staticmethod
    def _xy_to_uv(x: float, y: float) -> tuple[float, float]:
        denom = max(-2.0 * x + 12.0 * y + 3.0, _NORM_EPS)
        return (4.0 * x) / denom, (6.0 * y) / denom

    @staticmethod
    def _uv_to_xy(u: float, v: float) -> tuple[float, float]:
        denom = max(u - 4.0 * v + 2.0, _NORM_EPS)
        return (1.5 * u) / denom, v / denom

    @staticmethod
    def _xy_to_xyz(x: float, y: float) -> tuple[float, float, float]:
        y_safe = max(y, _SIGMA_EPS)
        return x / y_safe, 1.0, (1.0 - x - y_safe) / y_safe

    @classmethod
    def _build_bradford_matrix(cls, temperature: float, tint: float, device: torch.device) -> torch.Tensor:
        cache_key = (round(float(temperature), 4), round(float(tint), 4), str(device))
        cached = _WB_MATRIX_CACHE.get(cache_key)
        if cached is not None:
            return cached
        if len(_WB_MATRIX_CACHE) >= _MAX_WB_CACHE:
            _WB_MATRIX_CACHE.pop(next(iter(_WB_MATRIX_CACHE)))

        t_ref = _WB_REF_CCT
        mired_shift = temperature * (_WB_MIRED_WARM_SLOPE if temperature >= 0.0 else _WB_MIRED_COOL_SLOPE)
        t_dst = max(_WB_DST_CCT_MIN, min(_WB_DST_CCT_MAX, 1e6 / max(1e6 / t_ref + mired_shift, 40.0)))

        u0, v0 = cls._xy_to_uv(*cls._D65_XY)
        u_ref, v_ref = cls._xy_to_uv(*cls._cct_to_xy(t_ref))
        u_loc, v_loc = cls._xy_to_uv(*cls._cct_to_xy(t_dst))
        u_dst, v_dst = u0 + (u_loc - u_ref), v0 + (v_loc - v_ref)

        if abs(tint) > _EPS:
            u_m, v_m = cls._xy_to_uv(*cls._cct_to_xy(max(_CCT_MIN, t_dst - _WB_TINT_FINITE_DIFF_K)))
            u_p, v_p = cls._xy_to_uv(*cls._cct_to_xy(min(_CCT_MAX, t_dst + _WB_TINT_FINITE_DIFF_K)))
            nx, ny = -(v_p - v_m), (u_p - u_m)
            if ny > 0.0:
                nx, ny = -nx, -ny
            norm_len = max(math.hypot(nx, ny), _NORM_EPS)
            duv = (tint / 100.0) * _WB_TINT_DUV_MAX
            u_dst += duv * nx / norm_len
            v_dst += duv * ny / norm_len

        x_dst, y_dst = cls._uv_to_xy(u_dst, v_dst)

        f64 = dict(dtype=torch.float64)
        xyz_src = torch.tensor(cls._xy_to_xyz(*cls._D65_XY), **f64)
        xyz_dst = torch.tensor(cls._xy_to_xyz(x_dst, y_dst), **f64)
        m_s2x = torch.tensor(cls._SRGB_TO_XYZ, **f64)
        m_b = torch.tensor(cls._BRADFORD, **f64)

        lms_src = (m_b @ xyz_src).clamp(min=_SIGMA_EPS)
        lms_dst = (m_b @ xyz_dst).clamp(min=_SIGMA_EPS)
        m_adapt = torch.linalg.inv(m_b) @ torch.diag(lms_dst / lms_src) @ m_b
        m = (torch.linalg.inv(m_s2x) @ m_adapt @ m_s2x).to(device=device, dtype=torch.float32)
        _WB_MATRIX_CACHE[cache_key] = m
        return m

    @classmethod
    def _get_oklab_matrices(
        cls, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = str(device)
        mats = _OKLAB_MATRIX_CACHE.get(key)
        if mats is None:
            mats = (
                torch.tensor(cls._LIN_TO_OKLMS, dtype=torch.float32, device=device),
                torch.tensor(cls._OKLMS_TO_LIN, dtype=torch.float32, device=device),
                torch.tensor(cls._OKLMS_TO_LAB, dtype=torch.float32, device=device),
                torch.tensor(cls._LAB_TO_OKLMS, dtype=torch.float32, device=device),
            )
            _OKLAB_MATRIX_CACHE[key] = mats
        return mats

    @classmethod
    def _apply_oklab_vibrance_saturation(
        cls,
        lin_rgb: torch.Tensor,
        vibrance: float,
        saturation: float,
        skin_protection: float,
    ) -> torch.Tensor:
        m1, m1_inv, m2, m2_inv = cls._get_oklab_matrices(lin_rgb.device)

        lms = torch.matmul(lin_rgb, m1.T)
        lms_cbrt = torch.sign(lms) * lms.abs().pow(1.0 / 3.0)
        lab = torch.matmul(lms_cbrt, m2.T)

        L, a, b = lab[..., 0:1], lab[..., 1:2], lab[..., 2:3]
        C = torch.sqrt(a * a + b * b + 1e-12)

        if abs(saturation) > _EPS:
            if saturation >= 0.0:
                sat_scale = 1.0 + (saturation / 100.0) * _OKLAB_SAT_POS_GAIN
            else:
                sat_scale = max(0.0, 1.0 + (saturation / 100.0))
        else:
            sat_scale = 1.0

        vib_scale = torch.ones_like(C)
        if abs(vibrance) > _EPS:
            vib_norm = vibrance / 100.0
            if vib_norm >= 0.0:
                chroma_weight = (1.0 - torch.clamp(C / _OKLAB_CHROMA_NORM_POS, 0.0, 1.0)) ** _OKLAB_CHROMA_POW
                shadow_guard = torch.clamp((L - _OKLAB_SHADOW_MIN_L) / _OKLAB_SHADOW_SPAN_L, 0.0, 1.0)
                skin_attenuation: Union[float, torch.Tensor] = 1.0
                if skin_protection > _EPS:
                    hue = torch.atan2(b, a)
                    hue_diff = torch.atan2(
                        torch.sin(hue - _OKLAB_SKIN_HUE_RAD),
                        torch.cos(hue - _OKLAB_SKIN_HUE_RAD),
                    )
                    skin_hue_mask = torch.exp(-0.5 * (hue_diff / _OKLAB_SKIN_HUE_SIGMA) ** 2)
                    skin_chroma_mask = (
                        torch.clamp((C - _OKLAB_SKIN_C_MIN) / _OKLAB_SKIN_C_RISE, 0.0, 1.0)
                        * torch.clamp((_OKLAB_SKIN_C_MAX - C) / _OKLAB_SKIN_C_FALL, 0.0, 1.0)
                    )
                    skin_attenuation = 1.0 - skin_protection * skin_hue_mask * skin_chroma_mask
                vib_scale = 1.0 + vib_norm * _OKLAB_VIB_POS_GAIN * chroma_weight * shadow_guard * skin_attenuation
            else:
                chroma_weight = 1.0 - 0.50 * torch.clamp(C / _OKLAB_CHROMA_NORM_NEG, 0.0, 1.0)
                vib_scale = torch.clamp(1.0 + vib_norm * _OKLAB_VIB_NEG_GAIN * chroma_weight, min=0.0)

        total_scale = (sat_scale * vib_scale).clamp(0.0, _OKLAB_TOTAL_SCALE_MAX)
        lab_mod = torch.cat([L, a * total_scale, b * total_scale], dim=-1)

        lms_mod = torch.matmul(lab_mod, m2_inv.T)
        lin_mod = torch.matmul(lms_mod * lms_mod * lms_mod, m1_inv.T)

        lin_gray = (L * L * L).clamp(0.0, 1.0)

        delta = lin_mod - lin_gray
        t_high = torch.where(lin_mod > 1.0, (1.0 - lin_gray) / delta.clamp(min=_NORM_EPS), 1.0)
        t_low = torch.where(lin_mod < 0.0, lin_gray / (-delta).clamp(min=_NORM_EPS), 1.0)
        t_gamut = torch.minimum(t_high, t_low).amin(dim=-1, keepdim=True).clamp(0.0, 1.0)
        return (lin_gray + t_gamut * delta).clamp(0.0, 1.0)

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        temperature: float,
        tint: float,
        vibrance: float,
        saturation: float,
        skin_protection: float,
        preserve_luminance: float,
        highlight_protection: float,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
    ) -> io.NodeOutput:
        """Apply Bradford white balance and OKLab vibrance/saturation to an IMAGE batch."""
        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] == 0 or image.shape[-1] < 3:
            raise ValueError(
                "BABUL White Balance: 'image' must be a non-empty [B, H, W, C] tensor with C >= 3."
            )
        for name, val, lo, hi in (
            ("temperature", temperature, -100.0, 100.0),
            ("tint", tint, -100.0, 100.0),
            ("vibrance", vibrance, -100.0, 100.0),
            ("saturation", saturation, -100.0, 100.0),
            ("skin_protection", skin_protection, 0.0, 1.0),
            ("preserve_luminance", preserve_luminance, 0.0, 1.0),
            ("highlight_protection", highlight_protection, 0.0, 1.0),
        ):
            numeric_value = float(val)
            if not math.isfinite(numeric_value) or not (lo <= numeric_value <= hi):
                raise ValueError(
                    f"BABUL White Balance: '{name}' must be finite and between {lo} and {hi}, got {val}."
                )

        has_wb = abs(temperature) >= _EPS or abs(tint) >= _EPS
        has_chroma = abs(vibrance) >= _EPS or abs(saturation) >= _EPS
        if not has_wb and not has_chroma:
            return io.NodeOutput(image)

        orig_dtype = image.dtype
        with torch.inference_mode():
            img = image if image.dtype == torch.float32 else image.float()
            if not torch.isfinite(img).all():
                log.warning("Non-finite values detected in BABUL White Balance input; returning input image.")
                return io.NodeOutput(image)

            has_alpha = img.shape[-1] > 3
            lin_orig = _srgb_to_linear(img[..., :3])
            lin_work = lin_orig

            if has_wb:
                m_wb = cls._build_bradford_matrix(temperature, tint, img.device)
                lin_work = torch.matmul(lin_work, m_wb.T).clamp(min=0.0)

                if preserve_luminance > _EPS:
                    y_orig = (
                        _REC709_R * lin_orig[..., 0:1]
                        + _REC709_G * lin_orig[..., 1:2]
                        + _REC709_B * lin_orig[..., 2:3]
                    )
                    y_new = (
                        _REC709_R * lin_work[..., 0:1]
                        + _REC709_G * lin_work[..., 1:2]
                        + _REC709_B * lin_work[..., 2:3]
                    ).clamp(min=_STD_EPS)
                    lum_scale = torch.clamp(y_orig / y_new, min=_WB_LUM_RATIO_MIN, max=_WB_LUM_RATIO_MAX)
                    lin_work = (1.0 - preserve_luminance) * lin_work + preserve_luminance * lin_work * lum_scale

                hard = lin_work.clamp(0.0, 1.0)
                if highlight_protection > _EPS:
                    peak = float(m_wb.clamp(min=0.0).sum(dim=1).max().item())
                    soft = _soft_shoulder(lin_work, _HIGHLIGHT_KNEE, peak).clamp(0.0, 1.0)
                    lin_work = (1.0 - highlight_protection) * hard + highlight_protection * soft
                else:
                    lin_work = hard

            if has_chroma:
                lin_work = cls._apply_oklab_vibrance_saturation(
                    lin_work, vibrance, saturation, skin_protection
                )

            m = _prepare_image_mask(
                mask, img.shape[0], img.shape[1], img.shape[2],
                bool(invert_mask), img.device, "BABUL White Balance",
            )
            if m is not None:
                lin_work = lin_work * m + lin_orig * (1.0 - m)

            srgb_out = torch.clamp(_linear_to_srgb(lin_work), 0.0, 1.0)
            if has_alpha:
                srgb_out = torch.cat([srgb_out, img[..., 3:]], dim=-1)

            if not torch.isfinite(srgb_out).all():
                log.warning("Non-finite values detected in BABUL White Balance output; returning input image.")
                return io.NodeOutput(image)

            out = srgb_out if srgb_out.dtype == orig_dtype else srgb_out.to(dtype=orig_dtype)
            return io.NodeOutput(out)


# --------------------------------------------------------------------------- #
# Node: guided-filter backlit shadow recovery, highlights, clarity & denoise
# --------------------------------------------------------------------------- #
class BabulShadowClarity(io.ComfyNode):
    """Pure mathematical backlit shadow recovery, active highlights, halo-free clarity, and shadow denoise node."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Define the V3 input/output schema for BABUL Shadow & Clarity."""
        return io.Schema(
            node_id="BabulShadowClarity",
            display_name="BABUL Shadow & Clarity",
            category=CATEGORY_IMAGE,
            description=(
                "Pure mathematical backlit shadow recovery, active highlights control, halo-free Guided Filter "
                "clarity (dehaze), shadow noise suppression, and micro-detail enhancement in IMAGE space—no .pth model required."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Float.Input(
                    "shadow_recovery", default=0.45, min=0.00, max=1.00, step=0.05,
                    tooltip="Asymmetric backlit shadow lift; anchors pure blacks and bright skies while lifting dark subjects (0 = off).",
                ),
                io.Float.Input(
                    "highlights", default=0.00, min=-1.00, max=1.00, step=0.05,
                    tooltip="Photographer's active highlights control: negative values recover/darken bright skies & windows, "
                            "positive values boost bright highlights (0 = off).",
                ),
                io.Float.Input(
                    "clarity", default=0.35, min=-0.50, max=1.00, step=0.05,
                    tooltip="Halo-free Guided Filter local contrast / dehaze pop (0 = off).",
                ),
                io.Float.Input(
                    "detail_enhance", default=0.20, min=0.00, max=1.00, step=0.05,
                    tooltip="Micro-detail sharpness gated away from flat noisy shadows (0 = off).",
                ),
                io.Float.Input(
                    "shadow_denoise", default=0.20, min=0.00, max=1.00, step=0.05,
                    tooltip="Edge-preserving smoothing in dark low-variance regions before shadow lifting (0 = off).",
                ),
                io.Float.Input(
                    "highlight_protection", default=0.85, min=0.00, max=1.00, step=0.05,
                    tooltip="Clipping guard above 0.85 linear RGB: rolls clarity/detail overshoots smoothly into [0, 1] "
                            "instead of hard-clipping flat white (0 = hard clip).",
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip="Optional mask to apply shadow & clarity selectively (white=1.0 affected, black=0.0 preserved).",
                ),
                io.Boolean.Input(
                    "invert_mask", default=False, optional=True,
                    tooltip="Invert the connected mask (shown only while a mask is connected).",
                ),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def validate_inputs(cls, **kwargs: Any) -> Union[bool, str]:
        """Validate numeric ranges before queuing."""
        for k, lo, hi in (
            ("shadow_recovery", 0.0, 1.0),
            ("highlights", -1.0, 1.0),
            ("clarity", -0.5, 1.0),
            ("detail_enhance", 0.0, 1.0),
            ("shadow_denoise", 0.0, 1.0),
            ("highlight_protection", 0.0, 1.0),
        ):
            if k in kwargs:
                v = float(kwargs[k])
                if not math.isfinite(v) or not (lo <= v <= hi):
                    return f"{k} must be between {lo} and {hi}"
        return True

    @staticmethod
    def _box_filter(x: torch.Tensor, radius: int) -> torch.Tensor:
        if x.shape[-2] <= 1 or x.shape[-1] <= 1:
            return x
        r = max(1, min(radius, x.shape[-2] - 1, x.shape[-1] - 1))
        k = 2 * r + 1
        padded = F.pad(x, (r, r, r, r), mode="reflect")
        horizontal = F.avg_pool2d(padded, kernel_size=(1, k), stride=1)
        return F.avg_pool2d(horizontal, kernel_size=(k, 1), stride=1)

    @classmethod
    def _guided_filter(cls, guide: torch.Tensor, radius: int, eps: float) -> torch.Tensor:
        mean_i = cls._box_filter(guide, radius)
        mean_ii = cls._box_filter(guide * guide, radius)
        var_i = (mean_ii - mean_i * mean_i).clamp(min=0.0)
        a = var_i / (var_i + eps)
        b = mean_i - a * mean_i
        mean_a = cls._box_filter(a, radius)
        mean_b = cls._box_filter(b, radius)
        return (mean_a * guide + mean_b).clamp(0.0, 1.0)

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        shadow_recovery: float,
        highlights: float,
        clarity: float,
        detail_enhance: float,
        shadow_denoise: float,
        highlight_protection: float,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
    ) -> io.NodeOutput:
        """Apply Guided Filter shadow recovery, active highlights, clarity, and micro-detail enhancement."""
        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] == 0 or image.shape[-1] < 3:
            raise ValueError(
                "BABUL Shadow & Clarity: 'image' must be a non-empty [B, H, W, C] tensor with C >= 3."
            )
        for name, val, lo, hi in (
            ("shadow_recovery", shadow_recovery, 0.0, 1.0),
            ("highlights", highlights, -1.0, 1.0),
            ("clarity", clarity, -0.5, 1.0),
            ("detail_enhance", detail_enhance, 0.0, 1.0),
            ("shadow_denoise", shadow_denoise, 0.0, 1.0),
            ("highlight_protection", highlight_protection, 0.0, 1.0),
        ):
            numeric_value = float(val)
            if not math.isfinite(numeric_value) or not (lo <= numeric_value <= hi):
                raise ValueError(
                    f"BABUL Shadow & Clarity: '{name}' must be finite and between {lo} and {hi}, got {val}."
                )

        if (
            abs(shadow_recovery) < _EPS
            and abs(highlights) < _EPS
            and abs(clarity) < _EPS
            and abs(detail_enhance) < _EPS
            and abs(shadow_denoise) < _EPS
        ):
            return io.NodeOutput(image)

        orig_dtype = image.dtype
        with torch.inference_mode():
            img = image if image.dtype == torch.float32 else image.float()
            if not torch.isfinite(img).all():
                log.warning("Non-finite values detected in BABUL Shadow & Clarity input; returning input image.")
                return io.NodeOutput(image)

            has_alpha = img.shape[-1] > 3
            lin_orig = _srgb_to_linear(img[..., :3])

            h, w = img.shape[1], img.shape[2]
            min_dim = max(2, min(h, w))
            r_macro = max(_SC_MACRO_RADIUS_MIN, min(_SC_MACRO_RADIUS_MAX, int(round(min_dim * _SC_MACRO_RADIUS_FRAC))))
            r_micro = max(_SC_MICRO_RADIUS_MIN, min(_SC_MICRO_RADIUS_MAX, int(round(min_dim * _SC_MICRO_RADIUS_FRAC))))

            y_lin = (
                _REC709_R * lin_orig[..., 0:1]
                + _REC709_G * lin_orig[..., 1:2]
                + _REC709_B * lin_orig[..., 2:3]
            ).clamp(min=0.0)
            y_perc = torch.pow(y_lin.clamp(min=_SC_Y_EPS), 1.0 / _SC_GAMMA).permute(0, 3, 1, 2)

            base_micro = cls._guided_filter(y_perc, r_micro, eps=_SC_GUIDED_EPS_MICRO)
            y_clean = y_perc
            if shadow_denoise > _EPS:
                w_dn = shadow_denoise * ((1.0 - y_perc).clamp(0.0, 1.0) ** _SC_DENOISE_POW)
                y_clean = y_perc * (1.0 - w_dn) + base_micro * w_dn

            base_macro = cls._guided_filter(y_clean, r_macro, eps=_SC_GUIDED_EPS_MACRO)
            d_macro = y_clean - base_macro
            d_micro = y_clean - base_micro

            lift = 0.0
            if shadow_recovery > _EPS:
                alpha = shadow_recovery * _SC_SHADOW_LIFT_GAIN
                lift = (
                    alpha
                    * ((1.0 - base_macro).clamp(0.0, 1.0) ** _SC_SHADOW_HIGH_POW)
                    * (base_macro.clamp(min=_SC_Y_EPS) ** _SC_SHADOW_LOW_POW)
                )

            hl_delta = 0.0
            if highlights < -_EPS:
                pull = -highlights
                hl_delta = -(
                    pull
                    * _SC_HL_PULL_GAIN
                    * (base_macro ** _SC_HL_PULL_POW)
                    * (1.0 - _SC_HL_PULL_TAPER * base_macro)
                )
            elif highlights > _EPS:
                push = highlights
                hl_delta = (
                    push
                    * _SC_HL_PUSH_GAIN
                    * (base_macro ** _SC_HL_PUSH_POW)
                    * ((1.0 - base_macro).clamp(0.0, 1.0) ** _SC_HL_PUSH_SOFT_POW)
                )

            base_out = (base_macro + lift + hl_delta).clamp(0.0, 1.0)

            y_out = base_out + (1.0 + clarity * _SC_CLARITY_GAIN) * d_macro
            if detail_enhance > _EPS:
                detail_gate = torch.clamp((y_clean - _SC_DETAIL_GATE_MIN) / _SC_DETAIL_GATE_SPAN, 0.0, 1.0)
                y_out = y_out + (detail_enhance * _SC_DETAIL_GAIN) * detail_gate * d_micro

            y_out = y_out.clamp(0.0, _SC_Y_OUT_MAX).permute(0, 2, 3, 1)
            y_lin_out = torch.pow(y_out, _SC_GAMMA)

            gain_y = torch.clamp(y_lin_out / y_lin.clamp(min=_SC_RATIO_Y_MIN), min=0.0, max=_SC_RATIO_GAIN_MAX)
            lin_out = lin_orig * gain_y

            if shadow_recovery > _EPS:
                y_actual = y_lin * gain_y
                lift_mask = (1.0 - base_macro.permute(0, 2, 3, 1)).clamp(0.0, 1.0) ** _SC_CHROMA_COMP_POW
                sat_comp = 1.0 + _SC_CHROMA_COMP_GAIN * shadow_recovery * lift_mask
                lin_out = (y_actual + (lin_out - y_actual) * sat_comp).clamp(min=0.0)

            hard = lin_out.clamp(0.0, 1.0)
            if highlight_protection > _EPS:
                peak = (
                    1.0
                    + max(0.0, clarity) * _SC_PEAK_CLARITY_MARGIN
                    + detail_enhance * _SC_PEAK_DETAIL_MARGIN
                    + shadow_recovery * _SC_PEAK_SHADOW_MARGIN
                    + max(0.0, highlights) * _SC_PEAK_HIGHLIGHT_MARGIN
                )
                soft = _soft_shoulder(lin_out, _HIGHLIGHT_KNEE, peak).clamp(0.0, 1.0)
                lin_out = (1.0 - highlight_protection) * hard + highlight_protection * soft
            else:
                lin_out = hard

            m = _prepare_image_mask(
                mask, img.shape[0], img.shape[1], img.shape[2],
                bool(invert_mask), img.device, "BABUL Shadow & Clarity",
            )
            if m is not None:
                lin_out = lin_out * m + lin_orig * (1.0 - m)

            srgb_out = torch.clamp(_linear_to_srgb(lin_out), 0.0, 1.0)
            if has_alpha:
                srgb_out = torch.cat([srgb_out, img[..., 3:]], dim=-1)

            if not torch.isfinite(srgb_out).all():
                log.warning("Non-finite values detected in BABUL Shadow & Clarity output; returning input image.")
                return io.NodeOutput(image)

            out = srgb_out if srgb_out.dtype == orig_dtype else srgb_out.to(dtype=orig_dtype)
            return io.NodeOutput(out)
