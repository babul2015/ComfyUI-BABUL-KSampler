import math
from typing import Optional
import torch
import nodes
import comfy.samplers
import comfy.model_sampling
from comfy_api.latest import io


class BabulKSampler(io.ComfyNode):
    @classmethod
    def _babul_math_input(cls) -> io.DynamicCombo.Input:
        return io.DynamicCombo.Input(
            "babul_math",
            options=[
                io.DynamicCombo.Option("turbo_cfg1", [
                    io.Float.Input(
                        "turbo_fft_boost",
                        default=1.06,
                        min=0.90,
                        max=1.30,
                        step=0.01,
                        tooltip="Band-Pass 2D FFT high-frequency detail boost in latent space (1.00 = neutral).",
                    ),
                    io.Float.Input(
                        "turbo_lookahead",
                        default=0.08,
                        min=-0.20,
                        max=0.30,
                        step=0.02,
                        tooltip="x0 trajectory extrapolation using consecutive step differences (0.00 = neutral).",
                    ),
                    io.Float.Input(
                        "active_sigma_max",
                        default=0.95,
                        min=0.20,
                        max=1.00,
                        step=0.05,
                        tooltip="Upper progress threshold where corrections begin (0.90-1.00 recommended for crisp text & details).",
                    ),
                    io.Float.Input(
                        "micro_noise",
                        default=0.05,
                        min=0.00,
                        max=0.30,
                        step=0.01,
                        tooltip="Deterministic mid-step texture entropy; automatically disabled on the final step (0.00 = neutral).",
                    ),
                    io.Float.Input(
                        "detail_sigma_shift",
                        default=0.05,
                        min=-0.20,
                        max=0.20,
                        step=0.01,
                        tooltip="Detail Daemon style shift: slightly scales model sigma and effective step amplitude in mid-steps (0.00 = neutral).",
                    ),
                ]),
                io.DynamicCombo.Option("cfg_guided", [
                    io.Float.Input(
                        "ols_alpha",
                        default=0.50,
                        min=0.0,
                        max=1.0,
                        step=0.05,
                        tooltip="Least-squares (OLS) uncond scaling computed in noise/velocity space (0.0 = neutral).",
                    ),
                    io.Float.Input(
                        "ema_beta",
                        default=0.20,
                        min=0.0,
                        max=0.80,
                        step=0.05,
                        tooltip="Step-windowed normalized EMA; linearly tapers from 25% to 5% remaining steps and disables below 5% (0.0 = neutral).",
                    ),
                    io.Float.Input(
                        "orthogonal_eta",
                        default=0.50,
                        min=0.0,
                        max=1.0,
                        step=0.05,
                        tooltip="Dampens parallel guidance component to prevent oversaturation and color burn (1.0 = neutral).",
                    ),
                    io.Float.Input(
                        "fft_detail_boost",
                        default=1.15,
                        min=0.80,
                        max=1.60,
                        step=0.05,
                        tooltip="Band-Pass 2D FFT boost applied to the guidance difference vector (1.0 = neutral).",
                    ),
                    io.Float.Input(
                        "rms_ratio",
                        default=1.50,
                        min=0.0,
                        max=5.0,
                        step=0.10,
                        tooltip="Post-FFT relative RMS norm cap; channel-wise for Flow models, global for EPS/V-Pred (0.0 = neutral).",
                    ),
                    io.Float.Input(
                        "rescale_phi",
                        default=0.35,
                        min=0.0,
                        max=1.0,
                        step=0.05,
                        tooltip="Mean-preserving RescaleCFG in denoised/x0 space (0.0 = neutral).",
                    ),
                    io.Float.Input(
                        "micro_noise",
                        default=0.00,
                        min=0.00,
                        max=0.30,
                        step=0.01,
                        tooltip="Deterministic mid-step texture entropy applied before RescaleCFG (0.0 = neutral).",
                    ),
                    io.Float.Input(
                        "detail_sigma_shift",
                        default=0.00,
                        min=-0.20,
                        max=0.20,
                        step=0.01,
                        tooltip="Detail Daemon style shift: slightly scales model sigma and effective step amplitude in mid-steps (0.00 = neutral).",
                    ),
                ]),
                io.DynamicCombo.Option("off", []),
            ],
        )

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="BabulKSampler",
            display_name="BABUL KSampler",
            category="sampling",
            description=(
                "Enhanced ComfyUI V3 KSampler featuring Band-Pass 2D FFT detail boosting, "
                "noise-space OLS scaling, sigma-windowed EMA, orthogonal CFG projection, "
                "mean-preserving RescaleCFG, trajectory extrapolation, micro_noise, and detail_sigma_shift."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xffffffffffffffff,
                    control_after_generate=True,
                ),
                io.Int.Input("steps", default=12, min=1, max=10000),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
                io.Combo.Input(
                    "sampler_name",
                    options=comfy.samplers.KSampler.SAMPLERS,
                    default="euler",
                ),
                io.Combo.Input(
                    "scheduler",
                    options=comfy.samplers.KSampler.SCHEDULERS,
                    default="simple",
                ),
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Latent.Input("latent_image"),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
                cls._babul_math_input(),
            ],
            outputs=[
                io.Latent.Output(display_name="LATENT"),
            ],
        )

    @classmethod
    def _patch_babul_math(cls, model, babul_math: dict, seed: int):
        mode = babul_math.get("babul_math", "off")
        if mode == "off":
            return model

        model_sampling = model.get_model_object("model_sampling")
        const_cls = getattr(comfy.model_sampling, "CONST", type(None))
        is_flow = isinstance(model_sampling, const_cls) or hasattr(model_sampling, "shift")
        raw_smax = getattr(model_sampling, "sigma_max", 1.0)
        sigma_max = float(raw_smax.item() if torch.is_tensor(raw_smax) else raw_smax)

        def get_raw_sigma_norm(cur_sigma: float) -> float:
            if is_flow:
                return min(1.0, max(0.0, cur_sigma / max(sigma_max, 1e-6)))
            denom = max(math.atan(max(sigma_max, 1e-6)), 1e-6)
            return min(1.0, max(0.0, math.atan(max(cur_sigma, 0.0)) / denom))

        def get_schedule_progress(cur_sigma: float, transformer_options: dict, fallback_state: dict) -> tuple[float, bool]:
            """
            Returns remaining step progress [1.0 -> 0.0] and is_last_step from sample_sigmas.
            Handles shifted Flow schedules (shift=3/5) and partial denoise (<1.0) accurately.
            """
            sample_sigmas = transformer_options.get("sample_sigmas", None) if transformer_options else None
            if sample_sigmas is not None and len(sample_sigmas) >= 2:
                active_sigmas = sample_sigmas[:-1]
                total_steps = len(active_sigmas)
                step_idx = int((active_sigmas.float() - cur_sigma).abs().argmin().item())
                is_last_step = (step_idx >= total_steps - 1)
                rem_progress = 1.0 - (step_idx / max(total_steps - 1, 1))
                return rem_progress, is_last_step

            raw_sn = get_raw_sigma_norm(cur_sigma)
            if fallback_state["start_sigma_norm"] is None:
                fallback_state["start_sigma_norm"] = max(raw_sn, 1e-6)
            rem_progress = min(1.0, max(0.0, raw_sn / fallback_state["start_sigma_norm"]))
            is_last_step = (rem_progress <= 0.05)
            return rem_progress, is_last_step

        m = model.clone()

        # -------------------------------------------------------------
        # 1. Optional Detail Sigma Shift (model_function_wrapper)
        # -------------------------------------------------------------
        detail_sigma_shift = babul_math.get("detail_sigma_shift", 0.0)
        if abs(detail_sigma_shift) > 1e-5:
            prev_wrapper = m.model_options.get("model_function_wrapper")
            wrapper_state = {"start_sigma_norm": None}

            def babul_unet_wrapper(apply_model, params):
                t = params["timestep"]
                cur_s = float(t.float().mean().item())
                t_opts = params.get("c", {}).get("transformer_options", {})
                rem_prog, is_last = get_schedule_progress(cur_s, t_opts, wrapper_state)

                if not is_last and 0.10 < rem_prog < 0.85:
                    phase = (rem_prog - 0.10) / 0.75
                    bell = math.sin(math.pi * phase) ** 2
                    scale = max(0.70, min(1.30, 1.0 - detail_sigma_shift * bell))
                    new_params = dict(params)
                    new_params["timestep"] = t * scale
                else:
                    new_params = params

                if prev_wrapper is not None:
                    return prev_wrapper(apply_model, new_params)
                return apply_model(new_params["input"], new_params["timestep"], **new_params["c"])

            m.set_model_unet_function_wrapper(babul_unet_wrapper)

        # -------------------------------------------------------------
        # 2. Post-CFG Mathematical Engine
        # -------------------------------------------------------------
        state = {
            "last_sigma": None,
            "prev_ema": None,
            "ema_diff": None,
            "prev_x0": None,
            "cur_raw_x0": None,
            "start_sigma_norm": None,
            "hf_mask_cache": {},
            "warned_cfg_mismatch": False,
        }

        def get_bandpass_mask(h: int, w: int, device: torch.device, radius_start: float) -> torch.Tensor:
            key = (h, w, str(device), radius_start)
            mask = state["hf_mask_cache"].get(key)
            if mask is None:
                cy, cx = h // 2, w // 2
                yy = torch.arange(h, device=device, dtype=torch.float32).view(-1, 1) - cy
                xx = torch.arange(w, device=device, dtype=torch.float32).view(1, -1) - cx
                radius = torch.sqrt((yy / max(cy, 1)) ** 2 + (xx / max(cx, 1)) ** 2)
                rise = torch.clamp((radius - radius_start) / 0.35, 0.0, 1.0)
                fall = torch.clamp((1.15 - radius) / 0.30, 0.0, 1.0)
                mask = rise * fall
                state["hf_mask_cache"][key] = mask
            return mask

        def apply_fft_boost(tensor: torch.Tensor, boost: float, radius_start: float) -> torch.Tensor:
            if abs(boost - 1.0) <= 1e-4 or tensor.ndim < 4:
                return tensor
            h, w = tensor.shape[-2], tensor.shape[-1]
            try:
                hf_mask = get_bandpass_mask(h, w, tensor.device, radius_start)
                gain = 1.0 + (boost - 1.0) * hf_mask
                freq = torch.fft.fft2(tensor, norm="ortho")
                freq_shifted = torch.fft.fftshift(freq, dim=(-2, -1))
                return torch.fft.ifft2(
                    torch.fft.ifftshift(freq_shifted * gain, dim=(-2, -1)),
                    norm="ortho",
                ).real
            except RuntimeError:
                orig_dev = tensor.device
                hf_mask = get_bandpass_mask(h, w, torch.device("cpu"), radius_start)
                gain = 1.0 + (boost - 1.0) * hf_mask
                freq = torch.fft.fft2(tensor.cpu(), norm="ortho")
                freq_shifted = torch.fft.fftshift(freq, dim=(-2, -1))
                return torch.fft.ifft2(
                    torch.fft.ifftshift(freq_shifted * gain, dim=(-2, -1)),
                    norm="ortho",
                ).real.to(orig_dev)

        def apply_micro_noise(
            tensor: torch.Tensor,
            ref_std: torch.Tensor,
            rem_prog: float,
            is_last_step: bool,
            micro_noise: float,
            cur_sigma: float,
        ) -> torch.Tensor:
            if micro_noise <= 1e-5 or is_last_step or not (0.15 < rem_prog < 0.65):
                return tensor
            phase = (rem_prog - 0.15) / 0.50
            noise_env = math.sin(math.pi * phase)
            step_seed = (int(seed) ^ int(round(cur_sigma * 10000))) & 0x7fffffff
            try:
                gen = torch.Generator(device=tensor.device).manual_seed(step_seed)
                eps = torch.randn(tensor.shape, generator=gen, device=tensor.device, dtype=torch.float32)
            except RuntimeError:
                gen = torch.Generator(device="cpu").manual_seed(step_seed)
                eps = torch.randn(tensor.shape, generator=gen, device="cpu", dtype=torch.float32).to(tensor.device)
            if eps.ndim >= 4:
                eps = eps - eps.mean(dim=(-2, -1), keepdim=True)
            return tensor + eps * (micro_noise * noise_env * 0.12) * ref_std

        def lock_channel_mean(orig: torch.Tensor, modified: torch.Tensor) -> torch.Tensor:
            if orig.ndim < 4:
                return modified
            orig_mean = orig.mean(dim=(-2, -1), keepdim=True)
            new_mean = modified.mean(dim=(-2, -1), keepdim=True)
            return modified - new_mean + orig_mean

        def babul_post_cfg_fn(args):
            denoised = args["denoised"]
            cond_d = args["cond_denoised"]
            uncond_d = args["uncond_denoised"]
            s = args["cond_scale"]
            sigma = args["sigma"]
            m_opts = args.get("model_options", {})
            t_opts = m_opts.get("transformer_options", {})
            cur_sigma = float(sigma.float().mean().item())
            rem_prog, is_last_step = get_schedule_progress(cur_sigma, t_opts, state)
            micro_noise = babul_math.get("micro_noise", 0.0)

            # =========================================================
            # MODE 1: TURBO / CFG=1.0 ENGINE
            # =========================================================
            if mode == "turbo_cfg1":
                if abs(s - 1.0) > 1e-4 and not state["warned_cfg_mismatch"]:
                    print(f"[BABUL KSampler] Info: turbo_cfg1 is active with cfg={s} (cfg_guided is recommended for CFG>1 models).")
                    state["warned_cfg_mismatch"] = True

                turbo_fft = babul_math.get("turbo_fft_boost", 1.06)
                lookahead = babul_math.get("turbo_lookahead", 0.06)
                active_smax = babul_math.get("active_sigma_max", 1.00)

                if abs(turbo_fft - 1.0) <= 1e-4 and abs(lookahead) <= 1e-4 and micro_noise <= 1e-5:
                    return denoised

                d = denoised.float()

                if state["cur_raw_x0"] is None or state["cur_raw_x0"].shape != d.shape:
                    state["prev_x0"] = None
                    state["last_sigma"] = cur_sigma
                elif state["last_sigma"] is None or abs(cur_sigma - state["last_sigma"]) > 1e-6:
                    state["prev_x0"] = state["cur_raw_x0"]
                    state["last_sigma"] = cur_sigma
                state["cur_raw_x0"] = d.detach().clone()

                if rem_prog > active_smax or rem_prog <= 0.01:
                    return denoised

                ramp_in = min(1.0, (active_smax - rem_prog) / 0.15)
                ramp_out = min(1.0, rem_prog / 0.10)
                env = ramp_in * ramp_out

                d_work = d

                # 1. Band-Pass 2D FFT detail boost + DC mean lock
                if abs(turbo_fft - 1.0) > 1e-4:
                    eff_boost = 1.0 + (turbo_fft - 1.0) * env
                    d_work = apply_fft_boost(d_work, eff_boost, radius_start=0.30)
                    d_work = lock_channel_mean(d, d_work)

                # 2. Zero-mean deterministic micro-noise (disabled on final step)
                if micro_noise > 1e-5:
                    ref_std = d.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6) if d.ndim >= 4 else d.std().clamp(min=1e-6)
                    d_work = apply_micro_noise(d_work, ref_std, rem_prog, is_last_step, micro_noise, cur_sigma)

                # 3. x0 trajectory extrapolation applied last
                if abs(lookahead) > 1e-4 and state["prev_x0"] is not None:
                    d_work = d_work + (lookahead * env) * (d - state["prev_x0"])

                if not torch.isfinite(d_work).all():
                    return denoised

                return d_work.to(dtype=denoised.dtype)

            # =========================================================
            # MODE 2: CFG GUIDED ENGINE (CFG > 1.0 Models)
            # =========================================================
            if abs(s) < 1e-5:
                return denoised

            detail_boost = babul_math.get("fft_detail_boost", 1.15)
            fft_env = min(1.0, max(0.0, (0.85 - rem_prog) / 0.15))

            if abs(s - 1.0) < 1e-5:
                if (abs(detail_boost - 1.0) <= 1e-4 or fft_env <= 0.0) and micro_noise <= 1e-5:
                    return denoised
                d = denoised.float()
                eff_boost = 1.0 + (detail_boost - 1.0) * fft_env
                d_work = apply_fft_boost(d, eff_boost, radius_start=0.30)
                d_work = lock_channel_mean(d, d_work)
                if micro_noise > 1e-5:
                    ref_std = d.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6) if d.ndim >= 4 else d.std().clamp(min=1e-6)
                    d_work = apply_micro_noise(d_work, ref_std, rem_prog, is_last_step, micro_noise, cur_sigma)
                return d_work.to(dtype=denoised.dtype) if torch.isfinite(d_work).all() else denoised

            ols_alpha = babul_math.get("ols_alpha", 0.50)
            ema_beta = babul_math.get("ema_beta", 0.20)
            eta = babul_math.get("orthogonal_eta", 0.50)
            rms_ratio = babul_math.get("rms_ratio", 1.50)
            rescale_phi = babul_math.get("rescale_phi", 0.35)

            c = cond_d.float()
            u = uncond_d.float()
            global_dims = tuple(range(1, c.ndim))
            norm_dims = tuple(range(2, c.ndim)) if (is_flow and c.ndim >= 4) else global_dims

            # 1. OLS Regression Scaling in noise/velocity space (x - denoised)
            if ols_alpha > 0.0:
                x_in = args["input"].float()
                n_c = x_in - c
                n_u = x_in - u
                dot = (n_c * n_u).sum(dim=norm_dims, keepdim=True)
                norm_sq = (n_u * n_u).sum(dim=norm_dims, keepdim=True) + 1e-8
                alpha_opt = torch.clamp(dot / norm_sq, min=0.25, max=2.0)
                alpha = (1.0 - ols_alpha) + ols_alpha * alpha_opt
                u_eff = x_in - alpha * n_u
            else:
                u_eff = u

            diff = c - u_eff

            # 2. Step-Windowed Normalized EMA (tapers 25%->5%, zero below 5%)
            eff_ema_beta = ema_beta * min(1.0, max(0.0, (rem_prog - 0.05) / 0.20))
            if eff_ema_beta > 1e-4:
                if state["prev_ema"] is None or state["prev_ema"].shape != diff.shape:
                    state["ema_diff"] = diff.detach().clone()
                    state["prev_ema"] = state["ema_diff"]
                    state["last_sigma"] = cur_sigma
                else:
                    if state["last_sigma"] is None or abs(cur_sigma - state["last_sigma"]) > 1e-6:
                        state["prev_ema"] = state["ema_diff"]
                        state["last_sigma"] = cur_sigma
                    state["ema_diff"] = (1.0 - eff_ema_beta) * diff + eff_ema_beta * state["prev_ema"]
                diff_fb = state["ema_diff"]
            else:
                diff_fb = diff

            # 3. Orthogonal Vector Projection
            if abs(eta - 1.0) > 1e-5:
                c_norm = torch.linalg.vector_norm(c, dim=global_dims, keepdim=True) + 1e-8
                c_unit = c / c_norm
                diff_parallel = (diff_fb * c_unit).sum(dim=global_dims, keepdim=True) * c_unit
                diff_orthogonal = diff_fb - diff_parallel
                diff_proj = diff_orthogonal + eta * diff_parallel
            else:
                diff_proj = diff_fb

            # 4. Band-Pass 2D FFT Detail Boost
            eff_detail_boost = 1.0 + (detail_boost - 1.0) * fft_env
            diff_proj = apply_fft_boost(diff_proj, eff_detail_boost, radius_start=0.20)

            # 5. Relative RMS Norm Cap
            if rms_ratio > 0.0:
                c_rms = torch.sqrt(torch.mean(c * c, dim=norm_dims, keepdim=True) + 1e-8).clamp(min=1e-4)
                diff_rms = torch.sqrt(torch.mean(diff_proj * diff_proj, dim=norm_dims, keepdim=True) + 1e-8)
                max_allowed = rms_ratio * c_rms
                scale_factor = torch.minimum(
                    torch.ones_like(diff_rms),
                    max_allowed / (diff_rms + 1e-8),
                )
                diff_proj = diff_proj * scale_factor

            denoised_out = u_eff + s * diff_proj

            # 6. Mid-Step Deterministic Micro-Noise (before RescaleCFG)
            if micro_noise > 1e-5:
                ref_std = c.std(dim=norm_dims, keepdim=True).clamp(min=1e-6)
                denoised_out = apply_micro_noise(denoised_out, ref_std, rem_prog, is_last_step, micro_noise, cur_sigma)

            # 7. Mean-Preserving RescaleCFG in denoised/x0 space
            if rescale_phi > 0.0:
                ro_pos = c.std(dim=norm_dims, keepdim=True).clamp(min=1e-6)
                ro_cfg = denoised_out.std(dim=norm_dims, keepdim=True).clamp(min=1e-6)
                ratio = torch.clamp(ro_pos / ro_cfg, min=0.25, max=2.0)
                mu = denoised_out.mean(dim=norm_dims, keepdim=True)
                denoised_rescaled = (denoised_out - mu) * ratio + mu
                denoised_out = rescale_phi * denoised_rescaled + (1.0 - rescale_phi) * denoised_out

            if not torch.isfinite(denoised_out).all():
                return denoised

            return denoised_out.to(dtype=denoised.dtype)

        m.set_model_sampler_post_cfg_function(babul_post_cfg_fn)
        return m

    @classmethod
    def execute(
        cls,
        model,
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive,
        negative,
        latent_image,
        denoise: float,
        babul_math: dict,
    ) -> io.NodeOutput:
        patched_model = cls._patch_babul_math(model, babul_math, seed)

        out_latent = nodes.common_ksampler(
            patched_model,
            seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            latent_image,
            denoise=denoise,
        )[0]

        return io.NodeOutput(out_latent)


class BabulKSamplerMask(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="BabulKSamplerMask",
            display_name="BABUL KSampler (Mask)",
            category="sampling",
            description=(
                "BABUL KSampler with optional latent inpainting mask support. "
                "Denoises only the masked area (white=1.0) and preserves the rest untouched; "
                "invert_mask appears automatically when a mask is connected."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xffffffffffffffff,
                    control_after_generate=True,
                ),
                io.Int.Input("steps", default=12, min=1, max=10000),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
                io.Combo.Input(
                    "sampler_name",
                    options=comfy.samplers.KSampler.SAMPLERS,
                    default="euler",
                ),
                io.Combo.Input(
                    "scheduler",
                    options=comfy.samplers.KSampler.SCHEDULERS,
                    default="simple",
                ),
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Latent.Input("latent_image"),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Optional latent denoise mask (white=1.0 edits masked area, black=0.0 preserves original latent).",
                ),
                io.Boolean.Input(
                    "invert_mask",
                    default=False,
                    optional=True,
                    tooltip="Invert the connected mask so everything outside the white region is denoised instead.",
                ),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
                BabulKSampler._babul_math_input(),
            ],
            outputs=[
                io.Latent.Output(display_name="LATENT"),
            ],
        )

    @classmethod
    def _prepare_latent_with_mask(
        cls,
        latent_image: dict,
        mask: Optional[torch.Tensor],
        invert_mask: bool,
    ) -> dict:
        if mask is None:
            return latent_image

        latent = latent_image.copy()
        samples = latent["samples"]
        m = mask.float()

        if samples.ndim == 5:
            # 5D video latent: [B, C, T, H, W]
            if m.ndim == 2:
                m = m.unsqueeze(0).unsqueeze(0).unsqueeze(0)
            elif m.ndim == 3:
                if samples.shape[0] == 1 and m.shape[0] == samples.shape[2]:
                    m = m.unsqueeze(0).unsqueeze(0)
                else:
                    m = m.unsqueeze(1).unsqueeze(1)
            elif m.ndim == 4:
                m = m[:, :1].unsqueeze(2)
        else:
            # 4D image latent: [B, C, H, W]
            if m.ndim == 2:
                m = m.unsqueeze(0).unsqueeze(0)
            elif m.ndim == 3:
                m = m.unsqueeze(1)
            elif m.ndim == 4:
                m = m[:, :1, :, :]

        m = torch.clamp(m, 0.0, 1.0)
        if invert_mask:
            m = 1.0 - m

        latent["noise_mask"] = m
        return latent

    @classmethod
    def execute(
        cls,
        model,
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive,
        negative,
        latent_image,
        denoise: float,
        babul_math: dict,
        mask: Optional[torch.Tensor] = None,
        invert_mask: bool = False,
    ) -> io.NodeOutput:
        patched_model = BabulKSampler._patch_babul_math(model, babul_math, seed)
        prepared_latent = cls._prepare_latent_with_mask(latent_image, mask, invert_mask)

        out_latent = nodes.common_ksampler(
            patched_model,
            seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            prepared_latent,
            denoise=denoise,
        )[0]

        return io.NodeOutput(out_latent)
