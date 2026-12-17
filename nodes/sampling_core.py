"""Sampling engine, Fractional Spectral Noise, Spectral Flow/RES-SDE solver, and post-CFG math."""

# SPDX-License-Identifier: MIT

import inspect
import math
from collections import OrderedDict
from typing import Any, Optional, Union

import torch
from tqdm.auto import trange

import comfy.model_sampling
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview
import nodes
from comfy.k_diffusion import sampling as k_diffusion_sampling
from comfy_api.latest import io

from .common import (
    _EPS,
    _MAX_MASK_CACHE,
    _NORM_EPS,
    _SEED_MASK_64,
    _SIGMA_EPS,
    _STD_EPS,
    _is_channels_last_4d,
    _lru_get,
    _lru_put,
    log,
)

_FALLBACK_LAST_STEP_REM = 0.05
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

# Fractional Spectral Initial Noise presets and bounds (calibrated via empirical A/B tests)
_FRACTIONAL_SLOPE_MIN = -1.0
_FRACTIONAL_SLOPE_MAX = 0.60
_INITIAL_NOISE_MODES = frozenset({
    "Gaussian",
    "Organic Texture",
    "Soft Cinematic",
    "Fine Detail",
    "Custom Spectral Slope",
})
_INITIAL_NOISE_ALIASES: dict[str, str] = {
    "gaussian": "Gaussian",
    "organic_texture": "Organic Texture",
    "soft_cinematic": "Soft Cinematic",
    "fine_detail": "Fine Detail",
    "custom_spectral_slope": "Custom Spectral Slope",
}
_INITIAL_NOISE_PRESET_BETA: dict[str, float] = {
    "Gaussian": 0.0,
    "Organic Texture": 0.20,
    "Soft Cinematic": 0.35,
    "Fine Detail": -0.50,
}

# CFG guidance clamps
_OLS_ALPHA_MIN = 0.25
_OLS_ALPHA_MAX = 2.00
_RESCALE_RATIO_MIN = 0.25
_RESCALE_RATIO_MAX = 2.00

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


def _is_oom_error(err: RuntimeError) -> bool:
    oom_cls = getattr(torch, "OutOfMemoryError", ())
    return (isinstance(err, oom_cls) if oom_cls else False) or "out of memory" in str(err).lower()


# --------------------------------------------------------------------------- #
# Fractional Spectral Initial Noise
# --------------------------------------------------------------------------- #
def _resolve_initial_noise_beta(
    initial_noise: Any, node_name: str = "BABUL KSampler"
) -> tuple[str, float]:
    """Return ``(canonical_mode, beta)`` for the ``initial_noise`` DynamicCombo."""
    mode, opts = _parse_combo(initial_noise, "initial_noise", "Gaussian", node_name=node_name)
    mode = _INITIAL_NOISE_ALIASES.get(mode, mode)
    if mode not in _INITIAL_NOISE_MODES:
        log.warning("Unknown initial_noise mode %r; falling back to Gaussian.", mode)
        return "Gaussian", 0.0
    if mode == "Custom Spectral Slope":
        beta = float(opts.get("spectral_slope", 0.0))
        if not math.isfinite(beta):
            raise ValueError(
                f"{node_name}: 'spectral_slope' must be finite, got {beta}."
            )
        beta = max(_FRACTIONAL_SLOPE_MIN, min(_FRACTIONAL_SLOPE_MAX, beta))
        return mode, beta
    return mode, _INITIAL_NOISE_PRESET_BETA[mode]


def _fractional_spectral_mask(
    height: int, width: int, beta: float, device: torch.device
) -> torch.Tensor:
    """Build operator-variance-normalized 2D ``rfft2`` transfer ``H(q) / sqrt(v_H)``.

    Uses resolution-normalized frequency ``q = max(H, W) * sqrt(fx^2 + fy^2)`` so
    ``H(q) = (q^2 + 1)^(-beta / 4)`` yields ``P(q) = |H(q)|^2 = (q^2 + 1)^(-beta / 2)``.
    Scales by the exact full-plane Parseval operator variance ``v_H`` (handling even and
    odd ``rfft2`` Nyquist columns accurately) so expected per-pixel variance stays 1.0
    without forcing per-channel sample ``std=1``.
    """
    fy = torch.fft.fftfreq(height, d=1.0, device=device, dtype=torch.float32).view(-1, 1)
    fx = torch.fft.rfftfreq(width, d=1.0, device=device, dtype=torch.float32).view(1, -1)
    max_dim = float(max(height, width))
    q_sq = (max_dim * max_dim) * (fy * fy + fx * fx)
    transfer = torch.exp((-0.25 * beta) * torch.log1p(q_sq))

    weights = torch.full((width // 2 + 1,), 2.0, dtype=torch.float32, device=device)
    weights[0] = 1.0
    if width % 2 == 0:
        weights[-1] = 1.0

    v_h = (transfer.square() * weights.view(1, -1)).sum() / float(height * width)
    return transfer / torch.sqrt(v_h.clamp(min=_NORM_EPS))


def _apply_fractional_noise(noise: torch.Tensor, beta: float) -> torch.Tensor:
    """Apply FP32 2D fractional spectral shaping while keeping NestedTensor/Gaussian safe."""
    if abs(beta) <= _SIGMA_EPS:
        return noise
    if getattr(noise, "is_nested", False):
        return noise
    if not torch.is_tensor(noise) or noise.ndim < 4:
        return noise
    height, width = noise.shape[-2], noise.shape[-1]
    if height < 2 or width < 2:
        return noise

    orig_dtype = noise.dtype
    work = noise if orig_dtype == torch.float32 else noise.float()
    if not work.is_contiguous():
        work = work.contiguous()

    transfer = _fractional_spectral_mask(height, width, float(beta), work.device)
    spectrum = torch.fft.rfft2(work, dim=(-2, -1))
    filtered = torch.fft.irfft2(spectrum * transfer, s=(height, width), dim=(-2, -1))
    if not torch.isfinite(filtered).all():
        log.warning(
            "Non-finite values detected in fractional spectral noise (beta=%s); "
            "falling back to standard Gaussian noise.",
            beta,
        )
        return noise
    return filtered if filtered.dtype == orig_dtype else filtered.to(dtype=orig_dtype)


def _prepare_babul_noise(
    latent_samples: torch.Tensor,
    seed_u64: int,
    batch_inds: Any,
    beta: float,
) -> torch.Tensor:
    """Generate ComfyUI-compatible noise, using a true FP32 source for Fractional FFT."""
    if abs(beta) <= _SIGMA_EPS or getattr(latent_samples, "is_nested", False):
        return comfy.sample.prepare_noise(latent_samples, seed_u64, batch_inds)

    orig_dtype = latent_samples.dtype
    if orig_dtype == torch.float32:
        noise_fp32 = comfy.sample.prepare_noise(latent_samples, seed_u64, batch_inds)
    else:
        fp32_ref = torch.empty(
            latent_samples.shape,
            dtype=torch.float32,
            layout=latent_samples.layout,
            device="cpu",
        )
        noise_fp32 = comfy.sample.prepare_noise(fp32_ref, seed_u64, batch_inds)

    # Keep randn deterministic on CPU, then execute 2D FFT on the latent's compute device.
    target_device = latent_samples.device
    if target_device.type != "cpu" and noise_fp32.device != target_device:
        try:
            gpu_noise = noise_fp32.to(device=target_device)
            filtered_fp32 = _apply_fractional_noise(gpu_noise, beta)
        except RuntimeError as err:
            if _is_oom_error(err) and torch.cuda.is_available():
                torch.cuda.empty_cache()
            log.warning(
                "Fractional noise FFT failed on %s (%s); computing FFT on CPU.",
                target_device,
                err,
            )
            filtered_fp32 = _apply_fractional_noise(noise_fp32, beta)
    else:
        filtered_fp32 = _apply_fractional_noise(noise_fp32, beta)

    return filtered_fp32 if filtered_fp32.dtype == orig_dtype else filtered_fp32.to(dtype=orig_dtype)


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
        self._cached_sigmas_ref: Optional[torch.Tensor] = None
        self._cached_sigmas_shape: Optional[tuple[int, ...]] = None
        self._cached_active_cpu: Optional[torch.Tensor] = None

    def _sigma_norm(self, sigma: float) -> float:
        if self.is_flow:
            return min(1.0, max(0.0, sigma / self.sigma_max))
        denom = max(math.atan(self.sigma_max), _SIGMA_EPS)
        return min(1.0, max(0.0, math.atan(max(sigma, 0.0)) / denom))

    def _get_active_cpu(self, sample_sigmas: torch.Tensor) -> torch.Tensor:
        shape = tuple(sample_sigmas.shape)
        if (
            self._cached_sigmas_ref is sample_sigmas
            and self._cached_active_cpu is not None
            and self._cached_sigmas_shape == shape
        ):
            return self._cached_active_cpu
        active_cpu = sample_sigmas[:-1].detach().to(device="cpu", dtype=torch.float32)
        self._cached_sigmas_ref = sample_sigmas
        self._cached_sigmas_shape = shape
        self._cached_active_cpu = active_cpu
        return active_cpu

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
            active = self._get_active_cpu(sample_sigmas)
            total = active.numel()
            idx = int((active - cur_sigma).abs().argmin().item())
            rem = 1.0 - idx / max(total - 1, 1)
            return rem, idx >= total - 1, idx

        norm = self._sigma_norm(cur_sigma)
        if self._start_norm is None:
            self._start_norm = max(norm, _SIGMA_EPS)
        rem = min(1.0, max(0.0, norm / self._start_norm))
        return rem, rem <= _FALLBACK_LAST_STEP_REM, -1


def _unshifted_rfft2_radius(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Compute normalized radial frequency grid matching unshifted ``rfft2`` layout."""
    cy, cx = max(h // 2, 1), max(w // 2, 1)
    ky = (torch.fft.fftfreq(h, d=1.0, device=device, dtype=torch.float32) * float(h)).view(-1, 1)
    kx = (torch.fft.rfftfreq(w, d=1.0, device=device, dtype=torch.float32) * float(w)).view(1, -1)
    return torch.sqrt((ky / cy).square_() + (kx / cx).square_())


class _BandPass:
    """Band-pass 2D rFFT2 gain with a bounded LRU radial mask cache and CPU fallback."""

    def __init__(self) -> None:
        self._cache: OrderedDict[tuple[int, int, str, float], torch.Tensor] = OrderedDict()

    def _mask(self, h: int, w: int, device: torch.device, radius_start: float) -> torch.Tensor:
        key = (h, w, str(device), radius_start)
        mask = _lru_get(self._cache, key)
        if mask is None:
            radius = _unshifted_rfft2_radius(h, w, device)
            rise = torch.clamp((radius - radius_start) / _FFT_RISE_WIDTH, 0.0, 1.0)
            fall = torch.clamp((_FFT_FALL_TOP - radius) / _FFT_FALL_WIDTH, 0.0, 1.0)
            mask = rise.mul_(fall)
            _lru_put(self._cache, key, mask, _MAX_MASK_CACHE)
        return mask

    def _filter(self, tensor: torch.Tensor, boost: float, radius_start: float) -> torch.Tensor:
        h, w = tensor.shape[-2], tensor.shape[-1]
        gain = 1.0 + (boost - 1.0) * self._mask(h, w, tensor.device, radius_start)
        freq = torch.fft.rfft2(tensor, dim=(-2, -1), norm="ortho")
        return torch.fft.irfft2(freq * gain, s=(h, w), dim=(-2, -1), norm="ortho")

    def boost(self, tensor: torch.Tensor, boost: float, radius_start: float) -> torch.Tensor:
        """Apply radial band-pass 2D rFFT2 amplification on the last two spatial dimensions."""
        if (
            abs(boost - 1.0) <= _EPS
            or tensor.ndim < 4
            or tensor.shape[-2] < 2
            or tensor.shape[-1] < 2
        ):
            return tensor
        t_f32 = tensor if tensor.dtype == torch.float32 else tensor.float()
        try:
            return self._filter(t_f32, boost, radius_start)
        except RuntimeError as err:
            if tensor.device.type == "cpu":
                raise
            if _is_oom_error(err) and torch.cuda.is_available():
                torch.cuda.empty_cache()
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
    mask_cache: OrderedDict[tuple[int, int, str, float], torch.Tensor],
) -> torch.Tensor:
    """High-pass shape SDE noise in 2D rFFT2 space and normalize variance back to unit std.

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
        hp_mask = _lru_get(mask_cache, key)
        if hp_mask is None:
            radius = _unshifted_rfft2_radius(h, w, t.device)
            hp_mask = torch.clamp((radius - cutoff) / _SOLVER_HP_RAMP, 0.0, 1.0)
            _lru_put(mask_cache, key, hp_mask, _MAX_MASK_CACHE)

        freq = torch.fft.rfft2(t, dim=(-2, -1), norm="ortho")
        shaped = torch.fft.irfft2(freq * hp_mask, s=(h, w), dim=(-2, -1), norm="ortho")
        hp_std = shaped.std(dim=(-2, -1), keepdim=True, correction=0).clamp(min=_STD_EPS)
        return shaped / hp_std

    t_f32 = xi if xi.dtype == torch.float32 else xi.float()
    try:
        out = _run_hp(t_f32)
    except RuntimeError as err:
        if xi.device.type == "cpu":
            raise
        if _is_oom_error(err) and torch.cuda.is_available():
            torch.cuda.empty_cache()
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
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Single-eval-per-step 2nd-order multistep + frequency-shaped windowed SDE solver.

    Combines 2nd-order multistep curvature (Flow AB2 for CONST/Flow models, DPM-Solver++ 2M
    for EDM/EPS/V-Pred models) with variance-preserving windowed stochasticity whose low
    spatial frequencies can be locked via ``spectral_cutoff``.
    """
    extra_args = {} if extra_args is None else extra_args
    if noise_sampler is None:
        effective_seed = seed if seed is not None else extra_args.get("seed")
        noise_sampler = k_diffusion_sampling.default_noise_sampler(x, seed=effective_seed)

    s_in = x.new_ones([x.shape[0]])
    num_steps = max(len(sigmas) - 1, 0)
    old_denoised: Optional[torch.Tensor] = None
    mask_cache: OrderedDict[tuple[int, int, str, float], torch.Tensor] = OrderedDict()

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
                s_cur_safe = sigma_cur.clamp(min=_SIGMA_EPS)
                s_next_safe = sigma_next.clamp(min=_SIGMA_EPS)
                s_prev_safe = sigmas[i - 1].clamp(min=_SIGMA_EPS)
                h_cur = torch.log(s_cur_safe / s_next_safe).clamp(min=_SIGMA_EPS)
                h_prev = torch.log(s_prev_safe / s_cur_safe).clamp(min=_SIGMA_EPS)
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
                s_cur_safe = sigma_cur.clamp(min=_SIGMA_EPS)
                h_down = torch.log(s_cur_safe / sigma_down.clamp(min=_SIGMA_EPS))
                x = (sigma_down / s_cur_safe) * x - (-h_down).expm1() * denoised_eff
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
                    if torch.is_tensor(current_sigmas) or isinstance(
                        current_sigmas, (int, float)
                    ):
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
        self._cpu_gen = torch.Generator(device="cpu")
        self.cur_x0: Optional[torch.Tensor] = None
        self.prev_x0: Optional[torch.Tensor] = None
        self.ema: Optional[torch.Tensor] = None
        self.prev_ema: Optional[torch.Tensor] = None
        self._last_idx: Optional[int] = None
        self._last_sigma: Optional[float] = None

    def _advance(self, step_idx: int, cur_sigma: float) -> bool:
        """Return True when this model call starts a new sampler step."""
        if step_idx >= 0:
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
        step_seed = (
            self.seed ^ int(round(cur_sigma * _MICRO_NOISE_SIGMA_SCALE))
        ) & _RNG_SEED_MASK_31
        self._cpu_gen.manual_seed(step_seed)
        eps = torch.randn(
            tuple(tensor.shape), generator=self._cpu_gen, dtype=torch.float32
        ).to(tensor.device)
        if eps.ndim >= 4:
            eps = eps - eps.mean(dim=(-2, -1), keepdim=True)
        return tensor + eps * (amount * envelope * _NOISE_AMP_SCALE) * ref_std

    @staticmethod
    def _finish(denoised: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(out).all():
            log.warning(
                "Non-finite values detected in post-CFG output; falling back to vanilla denoised."
            )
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

        # Capture x0 trajectory even before active_max so prev_x0 is ready on the first active step.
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
            del x_in, n_c, n_u, dot, norm_sq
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
            del c_unit, parallel
        else:
            diff_proj = diff_fb

        diff_proj = self.bandpass.boost(diff_proj, 1.0 + (detail_boost - 1.0) * env, 0.20)

        if rms_ratio > 0.0:
            c_rms = torch.sqrt(
                torch.mean(c * c, dim=norm_dims, keepdim=True) + _NORM_EPS
            ).clamp(min=_EPS)
            d_rms = torch.sqrt(
                torch.mean(diff_proj * diff_proj, dim=norm_dims, keepdim=True) + _NORM_EPS
            )
            diff_proj = diff_proj * torch.minimum(
                torch.ones_like(d_rms), rms_ratio * c_rms / (d_rms + _NORM_EPS)
            )
            del c_rms, d_rms

        out = u_eff + s * diff_proj
        del diff_proj

        c_std: Optional[torch.Tensor] = None
        if noise > 1e-5 or rescale_phi > 0.0:
            c_std = c.std(dim=norm_dims, keepdim=True, correction=0).clamp(min=_STD_EPS)

        if noise > 1e-5 and c_std is not None:
            out = self._micro_noise(out, c_std, rem, is_last, noise, cur_sigma)

        if rescale_phi > 0.0 and c_std is not None:
            ro_cfg = out.std(dim=norm_dims, keepdim=True, correction=0).clamp(min=_STD_EPS)
            ratio = torch.clamp(c_std / ro_cfg, min=_RESCALE_RATIO_MIN, max=_RESCALE_RATIO_MAX)
            mu = out.mean(dim=norm_dims, keepdim=True)
            rescaled = (out - mu) * ratio + mu
            out = torch.lerp(out, rescaled, rescale_phi)

        return self._finish(denoised, out)


# --------------------------------------------------------------------------- #
# Parsing, validation, masking & patching
# --------------------------------------------------------------------------- #
def _parse_combo(
    value: Any, key: str, default: str, node_name: str = "BABUL KSampler"
) -> tuple[str, dict[str, Any]]:
    """Parse DynamicCombo value into ``(selected_key, options_dict)``."""
    if value is None:
        return default, {}
    if isinstance(value, str):
        return value, {}
    if not isinstance(value, dict):
        raise ValueError(f"{node_name}: '{key}' must be a DynamicCombo mapping or mode string.")
    if key not in value:
        log.warning(
            "%s: DynamicCombo '%s' missing expected key; keys present: %s",
            node_name,
            key,
            list(value.keys()),
        )
    selected = value.get(key, default)
    if not isinstance(selected, str):
        raise ValueError(f"{node_name}: '{key}' mode must be a string.")
    return selected, value


def _validate_latent_samples(samples: Any, node_name: str = "BABUL KSampler") -> bool:
    """Validate plain Tensor or ComfyUI NestedTensor latent samples; return ``is_nested``."""
    if getattr(samples, "is_nested", False):
        if not hasattr(samples, "unbind"):
            raise ValueError(
                f"{node_name}: NestedTensor 'latent_image[\"samples\"]' must support unbind()."
            )
        tensors = list(samples.unbind())
        if not tensors:
            raise ValueError(
                f"{node_name}: NestedTensor 'latent_image[\"samples\"]' cannot be empty."
            )
        for idx, tensor in enumerate(tensors):
            if not torch.is_tensor(tensor) or tensor.ndim < 3 or tensor.shape[0] == 0:
                raise ValueError(
                    f"{node_name}: NestedTensor stream [{idx}] must be a non-empty >=3D tensor."
                )
        return True

    if not torch.is_tensor(samples) or samples.ndim < 3 or samples.shape[0] == 0:
        raise ValueError(f"{node_name}: 'latent_image[\"samples\"]' must be a non-empty tensor.")
    return False


def _prepare_latent_with_mask(
    latent_image: dict[str, Any],
    mask: Optional[torch.Tensor],
    invert_mask: bool,
    node_name: str,
) -> dict[str, Any]:
    """Attach a ComfyUI-compatible image or video noise mask to a latent."""
    if not isinstance(latent_image, dict) or "samples" not in latent_image:
        raise ValueError(f"{node_name}: 'latent_image' must contain 'samples'.")

    raw_samples = latent_image["samples"]
    is_nested = _validate_latent_samples(raw_samples, node_name=node_name)
    if mask is None:
        return latent_image

    if getattr(mask, "is_nested", False):
        raise ValueError(
            f"{node_name}: NestedTensor masks are not supported; "
            "connect a standard tensor mask."
        )
    if not torch.is_tensor(mask) or mask.ndim < 2 or mask.ndim > 5 or mask.numel() == 0:
        raise ValueError(f"{node_name}: 'mask' must be a non-empty 2D-5D tensor.")

    samples = raw_samples.unbind()[0] if is_nested else raw_samples
    if not torch.is_tensor(samples) or samples.ndim not in (4, 5):
        raise ValueError(
            f"{node_name}: masked latent samples must be a 4D image or 5D video tensor."
        )

    target_hw = (samples.shape[-2], samples.shape[-1])
    m = mask

    if samples.ndim == 5:
        batch_size = samples.shape[0]
        frame_count = samples.shape[2]
        if m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        elif m.ndim == 3:
            if m.shape[0] == batch_size:
                if frame_count == batch_size and batch_size > 1:
                    log.warning(
                        "%s: 3D mask with shape[0]==B==T (%d) on a 5D "
                        "video latent is ambiguous; treating dim 0 as batch [B,1,1,H,W]. "
                        "Pass [B,T,H,W] or [B,1,T,H,W] for explicit per-frame masking.",
                        node_name,
                        batch_size,
                    )
                m = m.unsqueeze(1).unsqueeze(2)
            else:
                m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 4:
            if m.shape[-1] in (1, 3, 4) and _is_channels_last_4d(m, target_hw=target_hw):
                m = m.permute(0, 3, 1, 2)[:, :1, :, :].unsqueeze(2)
            elif batch_size == 1 and m.shape[0] > 1 and m.shape[1] == 1:
                m = m.permute(1, 0, 2, 3).unsqueeze(0)
            elif m.shape[0] == batch_size and m.shape[1] == 1:
                if frame_count == batch_size and batch_size > 1:
                    log.warning(
                        "%s: 4D [N,1,H,W] mask with N==B==T (%d) on a 5D "
                        "video latent is ambiguous; treating dim 0 as batch [B,1,1,H,W]. "
                        "Use [B,T,H,W] for per-frame masks.",
                        node_name,
                        batch_size,
                    )
                m = m.unsqueeze(2)
            elif m.shape[0] == 1 and m.shape[1] == 1:
                m = m.unsqueeze(2)
            elif m.shape[0] != batch_size and m.shape[1] == 1:
                raise ValueError(
                    f"{node_name}: [T,1,H,W] per-frame masks require "
                    "a single-video batch; use [B,T,H,W] for batched video."
                )
            else:
                m = m.unsqueeze(1)
        else:
            if m.shape[1] != 1:
                raise ValueError(
                    f"{node_name}: 5D video masks must have one channel in [B,1,T,H,W] layout."
                )
    else:
        if m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 3:
            m = m.unsqueeze(1)
        elif m.ndim == 4:
            if _is_channels_last_4d(m, target_hw=target_hw):
                m = m.permute(0, 3, 1, 2)[:, :1, :, :]
            elif m.shape[1] != 1:
                m = m[:, :1, :, :]
        else:
            raise ValueError(f"{node_name}: image latents accept 2D, 3D, or 4D masks.")

    m = m.to(device=samples.device, dtype=torch.float32)
    if not torch.isfinite(m).all():
        raise ValueError(f"{node_name}: 'mask' contains NaN or Inf values.")

    m = torch.clamp(m, 0.0, 1.0)
    if invert_mask:
        m = 1.0 - m

    latent = latent_image.copy()
    latent["noise_mask"] = m.contiguous()
    return latent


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
    node_name: str = "BABUL KSampler",
) -> tuple[int, float, bool]:
    """Validate sampler inputs and return ``(seed_64bit, denoise_clamped, is_nested)``."""
    if model is None:
        raise ValueError(f"{node_name}: 'model' input cannot be None.")
    if positive is None or negative is None:
        raise ValueError(
            f"{node_name}: 'positive' and 'negative' conditioning inputs are required."
        )
    if not isinstance(latent_image, dict) or "samples" not in latent_image:
        raise ValueError(
            f"{node_name}: 'latent_image' must be a latent dict containing 'samples'."
        )

    is_nested = _validate_latent_samples(latent_image["samples"], node_name=node_name)

    if int(steps) < 1:
        raise ValueError(f"{node_name}: 'steps' must be >= 1, got {steps}.")
    if not math.isfinite(float(cfg)) or float(cfg) < 0.0:
        raise ValueError(f"{node_name}: 'cfg' must be finite and >= 0.0, got {cfg}.")
    if sampler_name not in comfy.samplers.KSampler.SAMPLERS:
        raise ValueError(f"{node_name}: unknown sampler_name '{sampler_name}'.")
    if scheduler not in comfy.samplers.KSampler.SCHEDULERS:
        raise ValueError(f"{node_name}: unknown scheduler '{scheduler}'.")

    denoise_f = float(denoise)
    if not math.isfinite(denoise_f):
        raise ValueError(f"{node_name}: 'denoise' must be finite, got {denoise}.")
    denoise_clamped = max(0.0, min(1.0, denoise_f))
    if denoise_clamped != denoise_f:
        log.warning("denoise=%s clamped to [0.0, 1.0] -> %s.", denoise, denoise_clamped)

    seed_u64 = int(seed) & _SEED_MASK_64
    return seed_u64, denoise_clamped, is_nested


def _validate_widget_inputs(**kwargs: Any) -> Union[bool, str]:
    """Shared V3 validate_inputs logic for literal/unlinked sampler widgets."""
    if "steps" in kwargs and int(kwargs["steps"]) < 1:
        return "steps must be at least 1"
    if "start_at_step" in kwargs and int(kwargs["start_at_step"]) < 0:
        return "start_at_step must be >= 0"
    if "end_at_step" in kwargs and int(kwargs["end_at_step"]) < 0:
        return "end_at_step must be >= 0"
    if "add_noise" in kwargs and kwargs["add_noise"] not in ("enable", "disable"):
        return f"Invalid add_noise mode: {kwargs['add_noise']}"
    if (
        "return_with_leftover_noise" in kwargs
        and kwargs["return_with_leftover_noise"] not in ("disable", "enable")
    ):
        return (
            f"Invalid return_with_leftover_noise mode: "
            f"{kwargs['return_with_leftover_noise']}"
        )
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
            solver_mode, _ = _parse_combo(
                kwargs["custom_solver"], "custom_solver", "use_sampler_name"
            )
        except (TypeError, ValueError) as exc:
            return str(exc)
        if solver_mode not in ("use_sampler_name", "babul_spectral_sde"):
            return f"Invalid custom_solver mode: {solver_mode}"
    if "initial_noise" in kwargs:
        try:
            noise_mode, noise_opts = _parse_combo(
                kwargs["initial_noise"], "initial_noise", "Gaussian"
            )
        except (TypeError, ValueError) as exc:
            return str(exc)
        noise_mode = _INITIAL_NOISE_ALIASES.get(noise_mode, noise_mode)
        if noise_mode not in _INITIAL_NOISE_MODES:
            return f"Invalid initial_noise mode: {noise_mode}"
        if noise_mode == "Custom Spectral Slope" and "spectral_slope" in noise_opts:
            slope = float(noise_opts["spectral_slope"])
            if (
                not math.isfinite(slope)
                or not (_FRACTIONAL_SLOPE_MIN <= slope <= _FRACTIONAL_SLOPE_MAX)
            ):
                return (
                    f"spectral_slope must be between {_FRACTIONAL_SLOPE_MIN} "
                    f"and {_FRACTIONAL_SLOPE_MAX}"
                )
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


def _patch_babul_math(
    model: Any, babul_math: Any, seed: int, cfg: float, sampler_name: str
) -> Any:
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
    tracker = _ScheduleTracker(
        is_flow, sigma_max, use_schedule=sampler_name not in _SCHEDULE_FREE_SAMPLERS
    )

    cfg_is_one = abs(cfg - 1.0) < 1e-5
    if not history_enabled:
        log.info(
            "Sampler '%s' evaluates the model several times per step: turbo_lookahead and "
            "ema_beta are disabled (all other features stay active).",
            sampler_name,
        )
    if mode == "turbo_cfg1" and not cfg_is_one:
        log.info(
            "turbo_cfg1 is active with cfg=%s (cfg_guided is recommended for CFG>1 models).", cfg
        )

    m = model.clone()

    has_upstream_post_cfg = bool(
        m.model_options.get("sampler_post_cfg_function")
        or "sampler_cfg_function" in m.model_options
    )
    if mode == "cfg_guided":
        if cfg_is_one:
            log.warning(
                "cfg_guided with cfg=1.0: ComfyUI skips the uncond pass, so only the FFT "
                "detail boost is active (OLS/EMA/orthogonal/RMS/rescale need cfg != 1)."
            )
        if has_upstream_post_cfg:
            log.warning(
                "cfg_guided recomputes the CFG result and overrides CFG patches applied "
                "upstream (PerpNeg, CFGNorm, SLG, ...). Remove them or use 'off'."
            )
    elif has_upstream_post_cfg:
        log.warning(
            "turbo_cfg1 overrides upstream post-CFG / CFG patches (PerpNeg, CFGNorm, SLG, ...)."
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
# Shared V3 schema & execution
# --------------------------------------------------------------------------- #
def _babul_math_input() -> io.DynamicCombo.Input:
    return io.DynamicCombo.Input(
        "babul_math",
        options=[
            io.DynamicCombo.Option("off", []),
            io.DynamicCombo.Option("turbo_cfg1", [
                io.Float.Input(
                    "turbo_fft_boost", default=1.06, min=0.90, max=1.30, step=0.01,
                    tooltip=(
                        "Band-Pass 2D FFT high-frequency detail boost in latent space "
                        "(1.00 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "turbo_lookahead", default=0.08, min=-0.20, max=0.30, step=0.02,
                    tooltip=(
                        "x0 trajectory extrapolation using consecutive step differences "
                        "(0.00 = neutral). Disabled automatically for multi-evaluation samplers "
                        "(heun, dpm_2, ...)."
                    ),
                ),
                io.Float.Input(
                    "active_sigma_max", default=0.95, min=0.20, max=1.00, step=0.05,
                    tooltip=(
                        "Upper progress threshold where corrections begin "
                        "(0.90-1.00 recommended for crisp text & details)."
                    ),
                ),
                io.Float.Input(
                    "micro_noise", default=0.05, min=0.00, max=0.30, step=0.01,
                    tooltip=(
                        "Deterministic mid-step texture entropy; automatically disabled "
                        "on the final step (0.00 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "detail_sigma_shift", default=0.05, min=-0.20, max=0.20, step=0.01,
                    tooltip=(
                        "Detail Daemon style shift: slightly scales model sigma and effective "
                        "step amplitude in mid-steps (0.00 = neutral)."
                    ),
                ),
            ]),
            io.DynamicCombo.Option("cfg_guided", [
                io.Float.Input(
                    "ols_alpha", default=0.50, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "Least-squares (OLS) uncond scaling computed in noise/velocity space "
                        "(0.0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "ema_beta", default=0.20, min=0.0, max=0.80, step=0.05,
                    tooltip=(
                        "Step-windowed EMA of the guidance difference; linearly tapers from 25% "
                        "to 5% remaining steps and disables below 5% (0.0 = neutral). "
                        "Disabled for multi-evaluation samplers."
                    ),
                ),
                io.Float.Input(
                    "orthogonal_eta", default=0.50, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "Dampens parallel guidance component to prevent oversaturation and color "
                        "burn (1.0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "fft_detail_boost", default=1.15, min=0.80, max=1.60, step=0.05,
                    tooltip=(
                        "Band-Pass 2D FFT boost applied to the guidance difference vector; "
                        "fades in/out at the start/end (1.0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "rms_ratio", default=1.50, min=0.0, max=5.0, step=0.10,
                    tooltip=(
                        "Post-FFT relative RMS norm cap; channel-wise for Flow models, "
                        "global for EPS/V-Pred (0.0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "rescale_phi", default=0.35, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "Mean-preserving std matching against the cond prediction in "
                        "denoised/x0 space (0.0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "micro_noise", default=0.00, min=0.00, max=0.30, step=0.01,
                    tooltip=(
                        "Deterministic mid-step texture entropy applied before the std matching "
                        "(0.0 = neutral)."
                    ),
                ),
                io.Float.Input(
                    "detail_sigma_shift", default=0.00, min=-0.20, max=0.20, step=0.01,
                    tooltip=(
                        "Detail Daemon style shift: slightly scales model sigma and effective "
                        "step amplitude in mid-steps (0.00 = neutral)."
                    ),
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
                    tooltip=(
                        "Multistep solver order (only 1 model evaluation per step; "
                        "3x faster than seeds_3)."
                    ),
                ),
                io.Float.Input(
                    "eta", default=0.35, min=0.00, max=1.50, step=0.05,
                    tooltip=(
                        "Stochasticity strength inside the active window "
                        "(0.0 = deterministic ODE, 0.35 = organic texture)."
                    ),
                ),
                io.Float.Input(
                    "spectral_cutoff", default=0.25, min=0.00, max=0.60, step=0.05,
                    tooltip=(
                        "Locks low spatial frequencies up to this radius so SDE noise adds "
                        "pores/hair/fabric without shifting pose or layout (0.0 = white noise)."
                    ),
                ),
                io.Float.Input(
                    "eta_start", default=0.85, min=0.10, max=1.00, step=0.05,
                    tooltip=(
                        "Remaining progress below which stochasticity turns on "
                        "(preserves initial layout above this threshold)."
                    ),
                ),
                io.Float.Input(
                    "eta_end", default=0.15, min=0.00, max=0.90, step=0.05,
                    tooltip=(
                        "Remaining progress below which eta returns to 0.0 "
                        "(deterministic final detail cleanup)."
                    ),
                ),
                io.Float.Input(
                    "s_noise", default=1.00, min=0.80, max=1.20, step=0.02,
                    tooltip="Fresh noise amplitude multiplier.",
                ),
            ]),
        ],
    )


def _initial_noise_input() -> io.DynamicCombo.Input:
    return io.DynamicCombo.Input(
        "initial_noise",
        options=[
            io.DynamicCombo.Option("Gaussian", []),
            io.DynamicCombo.Option("Organic Texture", []),
            io.DynamicCombo.Option("Soft Cinematic", []),
            io.DynamicCombo.Option("Fine Detail", []),
            io.DynamicCombo.Option("Custom Spectral Slope", [
                io.Float.Input(
                    "spectral_slope",
                    default=0.0,
                    min=_FRACTIONAL_SLOPE_MIN,
                    max=_FRACTIONAL_SLOPE_MAX,
                    step=0.05,
                    tooltip=(
                        "Fractional 2D spectral slope beta (-0.50 = fine detail, "
                        "0.00 = standard Gaussian, +0.20 = organic texture, "
                        "+0.35 = soft cinematic; values above +0.45 may alter composition "
                        "on Flow models)."
                    ),
                ),
            ]),
        ],
    )


def _sampler_inputs(with_mask: bool) -> list[Any]:
    """Input list shared by BabulKSampler and BabulKSamplerMask (order matters for workflows)."""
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
                tooltip=(
                    "Optional latent denoise mask (white=1.0 edits masked area, "
                    "black=0.0 preserves original latent)."
                ),
            ),
            io.Boolean.Input(
                "invert_mask", default=False, optional=True,
                tooltip=(
                    "Invert the connected mask so everything outside the white region is "
                    "denoised instead (shown only while a mask is connected)."
                ),
            ),
        ]
    inputs += [
        io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
        _babul_math_input(),
        _custom_solver_input(),
        _initial_noise_input(),
    ]
    return inputs


def _advanced_sampler_inputs() -> list[Any]:
    """Input list for BABUL KSampler (Advanced), matching stock KSamplerAdvanced controls."""
    return [
        io.Model.Input("model"),
        io.Combo.Input(
            "add_noise", options=["enable", "disable"], default="enable",
            tooltip="Enable to add initial noise; disable for second-pass refinement.",
        ),
        io.Int.Input("noise_seed", default=0, min=0, max=_SEED_MASK_64, control_after_generate=True),
        io.Int.Input("steps", default=12, min=1, max=10000),
        io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
        io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS, default="euler"),
        io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS, default="simple"),
        io.Conditioning.Input("positive"),
        io.Conditioning.Input("negative"),
        io.Latent.Input("latent_image"),
        io.Mask.Input(
            "mask", optional=True,
            tooltip=(
                "Optional latent denoise mask (white=1.0 edits masked area, "
                "black=0.0 preserves original latent)."
            ),
        ),
        io.Boolean.Input(
            "invert_mask", default=False, optional=True,
            tooltip=(
                "Invert the connected mask so everything outside the white region is "
                "denoised instead (shown only while a mask is connected)."
            ),
        ),
        io.Int.Input(
            "start_at_step", default=0, min=0, max=10000,
            tooltip="Schedule step index at which denoising begins.",
        ),
        io.Int.Input(
            "end_at_step", default=10000, min=0, max=10000,
            tooltip="Schedule step index at which denoising stops.",
        ),
        io.Combo.Input(
            "return_with_leftover_noise", options=["disable", "enable"], default="disable",
            tooltip=(
                "Enable to leave remaining noise at end_at_step for a subsequent "
                "refinement pass; disable to fully denoise."
            ),
        ),
        _babul_math_input(),
        _custom_solver_input(),
        _initial_noise_input(),
    ]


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


def _unwrap_ksampler_output(out: Any, node_name: str = "BABUL KSampler") -> dict[str, Any]:
    """Safely extract the LATENT dictionary from ``nodes.common_ksampler`` return values."""
    if isinstance(out, tuple):
        if len(out) == 0:
            raise RuntimeError(f"{node_name}: common_ksampler returned an empty tuple.")
        out = out[0]
    if not isinstance(out, dict) or "samples" not in out:
        raise RuntimeError(
            f"{node_name}: common_ksampler returned unexpected type {type(out).__name__}; "
            "expected a LATENT dictionary."
        )
    return out


def _run_stock_sampler_with_noise(
    patched_model: Any,
    seed_u64: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    positive: Any,
    negative: Any,
    latent_image: dict[str, Any],
    denoise: float,
    beta: float,
    disable_noise: bool = False,
    start_step: Optional[int] = None,
    last_step: Optional[int] = None,
    force_full_denoise: bool = False,
) -> dict[str, Any]:
    """Mirror ``nodes.common_ksampler`` while shaping initial noise from a true FP32 source."""
    latent_samples = _fix_empty_latent_channels(patched_model, latent_image)
    batch_inds = latent_image.get("batch_index", None)
    if disable_noise:
        noise = comfy.sample.prepare_empty_noise(latent_samples)
    else:
        noise = _prepare_babul_noise(latent_samples, seed_u64, batch_inds, beta)
    noise_mask = latent_image.get("noise_mask", None)
    callback = latent_preview.prepare_callback(patched_model, steps)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

    samples = comfy.sample.sample(
        patched_model,
        noise,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_samples,
        denoise=denoise,
        disable_noise=disable_noise,
        start_step=start_step,
        last_step=last_step,
        force_full_denoise=force_full_denoise,
        noise_mask=noise_mask,
        callback=callback,
        disable_pbar=disable_pbar,
        seed=seed_u64,
    )
    out = _without_ratio_keys(latent_image)
    out["samples"] = samples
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
    beta: float = 0.0,
    disable_noise: bool = False,
    start_step: Optional[int] = None,
    last_step: Optional[int] = None,
    force_full_denoise: bool = False,
) -> dict[str, Any]:
    if denoise <= 0.0:
        return _without_ratio_keys(latent_image)

    model_sampling = patched_model.get_model_object("model_sampling")
    is_flow = _is_flow_model_sampling(model_sampling)

    if denoise > 0.9999:
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, steps).cpu()
    else:
        total_steps = int(steps / denoise)
        if total_steps < 1:
            return _without_ratio_keys(latent_image)
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, total_steps).cpu()
        sigmas = sigmas[-(steps + 1):]

    if last_step is not None and last_step < (len(sigmas) - 1):
        sigmas = sigmas[:last_step + 1]
    if force_full_denoise and sigmas.numel() > 0:
        sigmas = sigmas.clone()
        sigmas[-1] = 0
    if start_step is not None:
        if start_step < (len(sigmas) - 1):
            sigmas = sigmas[start_step:]
        else:
            return _without_ratio_keys(latent_image)

    if sigmas.numel() < 2:
        return _without_ratio_keys(latent_image)

    latent_samples = _fix_empty_latent_channels(patched_model, latent_image)
    batch_inds = latent_image.get("batch_index", None)
    if disable_noise:
        noise = comfy.sample.prepare_empty_noise(latent_samples)
    else:
        noise = _prepare_babul_noise(latent_samples, seed_u64, batch_inds, beta)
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
            "seed": seed_u64,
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


def _check_output_samples(out_samples: Any, node_name: str = "BABUL KSampler") -> None:
    if getattr(out_samples, "is_nested", False) and hasattr(out_samples, "unbind"):
        for idx, tensor in enumerate(out_samples.unbind()):
            if torch.is_tensor(tensor) and not torch.isfinite(tensor).all():
                log.warning(
                    "%s: Output NestedTensor stream [%d] contains NaN or Inf values.",
                    node_name,
                    idx,
                )
        return

    if torch.is_tensor(out_samples):
        if not torch.isfinite(out_samples).all():
            log.warning("%s: Output latent contains NaN or Inf values.", node_name)
        elif (
            out_samples.numel() > 1
            and float(out_samples.float().std(correction=0).item()) < _STD_EPS
        ):
            log.warning(
                "%s: Output latent has near-zero variance (possible empty/flat result).",
                node_name,
            )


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
    initial_noise: Any = None,
    disable_noise: bool = False,
    start_step: Optional[int] = None,
    last_step: Optional[int] = None,
    force_full_denoise: bool = False,
    node_name: str = "BABUL KSampler",
) -> dict[str, Any]:
    seed_u64, denoise_clamped, is_nested = _validate_sampler_inputs(
        model, seed, steps, cfg, sampler_name, scheduler, positive, negative,
        latent_image, denoise, node_name=node_name,
    )
    math_mode, _ = _parse_combo(babul_math, "babul_math", "off", node_name=node_name)
    solver_mode, solver_opts = _parse_combo(
        custom_solver, "custom_solver", "use_sampler_name", node_name=node_name
    )
    if solver_mode not in ("use_sampler_name", "babul_spectral_sde"):
        log.warning("Unknown custom_solver %r; falling back to sampler_name.", solver_mode)
        solver_mode = "use_sampler_name"

    noise_mode, beta = _resolve_initial_noise_beta(initial_noise, node_name=node_name)

    if is_nested:
        if math_mode != "off" or solver_mode != "use_sampler_name":
            raise ValueError(
                f"{node_name}: 'babul_math' and 'babul_spectral_sde' do not support "
                "NestedTensor multimodal latents. Set babul_math='off' and "
                "custom_solver='use_sampler_name'."
            )
        if not disable_noise and abs(beta) > _SIGMA_EPS:
            log.warning(
                "%s: initial_noise=%r (beta=%s) is not supported on NestedTensor "
                "multimodal latents; falling back to standard Gaussian noise.",
                node_name,
                noise_mode,
                beta,
            )
            beta = 0.0

    effective_sampler = "babul_spectral_sde" if solver_mode == "babul_spectral_sde" else sampler_name
    patched = _patch_babul_math(model, babul_math, seed_u64, cfg, effective_sampler)

    if solver_mode == "babul_spectral_sde":
        out = _run_custom_spectral_solver(
            patched, seed_u64, steps, cfg, scheduler,
            positive, negative, latent_image, denoise_clamped, solver_opts,
            beta=beta, disable_noise=disable_noise,
            start_step=start_step, last_step=last_step, force_full_denoise=force_full_denoise,
        )
    elif disable_noise or abs(beta) <= _SIGMA_EPS:
        raw_out = nodes.common_ksampler(
            patched, seed_u64, steps, cfg, sampler_name, scheduler,
            positive, negative, latent_image, denoise=denoise_clamped,
            disable_noise=disable_noise, start_step=start_step,
            last_step=last_step, force_full_denoise=force_full_denoise,
        )
        out = _unwrap_ksampler_output(raw_out, node_name=node_name)
    else:
        out = _run_stock_sampler_with_noise(
            patched, seed_u64, steps, cfg, sampler_name, scheduler,
            positive, negative, latent_image, denoise_clamped, beta,
            disable_noise=disable_noise, start_step=start_step,
            last_step=last_step, force_full_denoise=force_full_denoise,
        )

    if isinstance(out, dict) and "samples" in out:
        _check_output_samples(out["samples"], node_name=node_name)
    return out
