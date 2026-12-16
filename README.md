# ComfyUI-BABUL-KSampler

An enhanced **ComfyUI V3** (`comfy_api.latest`) `KSampler` node designed to improve typography accuracy, fine texture sharpness, and color/contrast stability across both **CFG=1.0 Turbo/Flow** models (`MOSS-Image Turbo`, `Flux`, etc.) and **CFG>1.0** guided models (`SDXL`, `SD1.5`, `Pony`, `SD3.5`, video models).

## Visual Comparison (MOSS-Image Turbo · CFG 1.0, 12 Steps)

| Built-in KSampler | Built-in BABUL-KSampler (`turbo_cfg1`) |
| :---: | :---: |
| <img width="381" height="202" alt="{C2DF6FCF-90B9-40F6-838F-27DB2AAE3E55}" src="https://github.com/user-attachments/assets/f8fb4ee1-b0a6-45a9-bc38-be75295f3214" /> | <img width="459" height="192" alt="{49AFE91B-72A3-410E-BB8F-EB3A07FD7CD4}" src="https://github.com/user-attachments/assets/776ed6aa-a007-483a-8502-7e5899e308eb" /> |
| *Garbled text ("MNISA"), softer textures* | *Clean "NVIDIA" text & sharper details* |

| `BABUL KSampler` | `BABUL KSampler (Mask)` — Mask Connected | `BABUL KSampler (Mask)` — Unconnected |
| :---: | :---: | :---: |
| ![BABUL KSampler](https://github.com/user-attachments/assets/b2e01409-d35b-4918-89d9-c1d045997926) | ![BABUL KSampler Mask Connected](https://github.com/user-attachments/assets/4232f31c-b739-4511-bdbe-6bf754a884e8) | ![BABUL KSampler Mask Unconnected](https://github.com/user-attachments/assets/38b75af1-c5d3-4bbc-96a3-66c08816971c) |
| *Standard node without mask clutter* | *`invert_mask` appears when wired* | *`invert_mask` stays hidden until wired* |

| Node | Category | Purpose |
| :--- | :--- | :--- |
| **BABUL KSampler** | `BABUL/sampling` | V3 KSampler with optional `turbo_cfg1` and `cfg_guided` post-CFG detail math (`off` = 1:1 stock KSampler). |
| **BABUL KSampler (Mask)** | `BABUL/sampling` | Same sampler with optional latent `mask` and dynamic `invert_mask` toggle (4D image & 5D video latents). |
| **BABUL White Balance** | `BABUL/image` | Post-VAE Bradford LMS white balance and perceptual OKLab vibrance/saturation with Gaussian skin protection. |
| **BABUL Shadow & Clarity** | `BABUL/image` | Post-VAE Guided-Filter backlit shadow recovery, halo-free clarity (dehaze), shadow denoise, and detail enhancement. |

## Mask Conventions & Technical Notes

- **Image Latent Masks:** Accepts `[H, W]`, `[B, H, W]`, `[B, 1, H, W]`, or `[B, H, W, 1]`.
- **Video Latent Masks (5D):** Accepts `[H, W]`, `[B, H, W]`, `[T, H, W]`, `[B, 1, H, W]`, `[B, T, H, W]`, `[T, 1, H, W]` (single-video batch), or channel-first `[B, 1, T, H, W]`. White (`1.0`) denoises/edits; black (`0.0`) preserves.
- **Sampler Behavior:** `turbo_lookahead` and `ema_beta` are automatically disabled on multi-evaluation / adaptive samplers (`heun`, `dpm_2`, `dpmpp_2s_ancestral`, `dpmpp_sde`, `dpm_adaptive`, etc.) while keeping all other modules active.
- **Development Checks:**
  ```bash
  python -m py_compile nodes.py __init__.py
  node --check web/babul_ksampler.js

## Features

- **`turbo_cfg1` Mode (for `cfg = 1.0` single-pass models):**
  - **Band-Pass 2D FFT Boost (`turbo_fft_boost`):** Amplifies mid-to-high spatial frequencies in latent space while suppressing DC drift and Nyquist corner grid artifacts.
  - **x0 Trajectory Extrapolation (`turbo_lookahead`):** Reduces first-order Euler lag using consecutive step `x0` differences.
  - **Schedule Window (`active_sigma_max`):** Uses `sample_sigmas` progress so shifted Flow schedules (`shift=3/5`) and partial `denoise < 1.0` passes stay aligned.
  - **Mid-Step Deterministic Entropy (`micro_noise`):** Injects zero-mean deterministic noise only in mid-steps (strictly disabled on the final step).
  - **Detail Sigma Shift (`detail_sigma_shift`):** Detail Daemon–style mid-step sigma and effective step amplitude adjustment (`0.00` = disabled).

- **`cfg_guided` Mode (for `cfg > 1.0` models):**
  - **Noise-Space OLS Scaling (`ols_alpha`):** Least-squares alignment of `uncond` scaling in `x - denoised` noise/velocity space.
  - **Step-Windowed Normalized EMA (`ema_beta`):** Smooths step-to-step guidance jitter; linearly tapers from 25% to 5% remaining steps and disables below 5% to preserve crisp final details.
  - **Orthogonal Projection (`orthogonal_eta`):** Dampens parallel guidance components that cause oversaturation while keeping structural/detail directions intact.
  - **Band-Pass 2D FFT Boost (`fft_detail_boost`) & Relative RMS Cap (`rms_ratio`):** Enhances detail bands safely (channel-wise for Flow models, global for EPS/V-Pred).
  - **Mean-Preserving RescaleCFG (`rescale_phi`):** Balances standard deviation in `denoised / x0` space around the channel mean to prevent brightness/color drift.

- **`off` Mode:**
  - Bypasses all patching and runs identically to ComfyUI's built-in `KSampler` for exact A/B comparisons.

## Releases & Parameter Guides

Full changelogs, technical breakdowns, and parameter guides are maintained per release (**[Latest Release](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/latest)**):
### `v2.5.0` — `BABUL KSampler (Advanced)`, Fractional Initial Noise (`initial_noise`), & Image `bypass` LED

- **New Node — `BABUL KSampler (Advanced)`**: Multi-pass step-bounded sampler with `add_noise`, `noise_seed`, `start_at_step`, `end_at_step`, `return_with_leftover_noise`, optional `mask` / `invert_mask`, plus all BABUL `babul_math`, `custom_solver`, and `initial_noise` controls. With defaults (`babul_math = "off"`, `custom_solver = "use_sampler_name"`, `initial_noise = "Gaussian"`), delegates directly to ComfyUI's stock `nodes.common_ksampler`.
- **Internal `bypass` Button (`BABUL White Balance` & `BABUL Shadow & Clarity`)**: Clean passthrough toggle with a custom blinking warm yellow-white LED inside the button (keeps the node solid and opaque instead of ComfyUI's transparent pink bypass overlay).
- **Fractional Spectral Initial Noise (`initial_noise`)**: Single resolution-normalized 2D `rfft2` transfer function $H(q) = (q^2 + 1)^{-\beta / 4}$ ($q = \max(H, W)\sqrt{f_x^2 + f_y^2}$) with exact full-plane Parseval operator-variance normalization, calibrated via empirical Flow/UNet A/B testing. On `NestedTensor` multimodal latents, `babul_math` and `babul_spectral_sde` are disallowed (`off` / `use_sampler_name` required), and non-`Gaussian` `initial_noise` logs a warning and falls back to `Gaussian`.

| `initial_noise` Option | Spectral Slope ($\beta$) | Character & When to Use |
| :--- | :--- | :--- |
| **`Gaussian`** *(default)* | `0.00` (bypasses FFT) | Standard ComfyUI starting noise; delegates directly to stock sampling. |
| **`Organic Texture`** | `+0.20` | Subtle low-to-mid correlation for richer organic scene depth without breaking layout. |
| **`Soft Cinematic`** | `+0.35` | Volumetric lighting feel, smooth tonal transitions, and multi-plane depth. |
| **`Fine Detail`** | `-0.50` | Mild high-frequency emphasis for crisper water, fabric, and micro-surface detail while staying faithful to the base composition. |
| **`Custom Spectral Slope`** | `-1.00` to `+0.60` (`spectral_slope`) | Continuous $\beta$ slider (`-0.60` to `+0.40` recommended; values above `+0.45` may alter composition on 128-ch Flow models). |

| Version | Highlights & Full Guide |
| :---: | :--- |
| **[v2.4.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.4.0)** | **`babul_spectral_sde` Custom Solver** (`1x` speed, FFT noise shaping) — [Parameter Guide](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.4.0#parameter-guide-custom_solver-settings-explained) |
| **[v2.3.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.3.0)** | **`BABUL Shadow & Clarity`** active `highlights` control & `highlight_protection` fix |
| **[v2.1.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.1.0)** | **`BABUL White Balance`** (Bradford LMS + OKLab `vibrance` & `saturation`) |
| **[v2.0.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.0.0)** | **`BABUL KSampler (Mask)`** & dynamic `invert_mask` UI |
 
### Available Nodes
- **`BABUL KSampler`:** Clean, mask-free sampler node (100% backward-compatible with existing workflows).
- **`BABUL KSampler (Mask)`:** Adds an optional `mask` input for latent inpainting (supports both 4D images and 5D video latents) and a smart **`invert_mask`** toggle that dynamically appears only when a mask cable is connected.

## Installation

Clone this repository into your `ComfyUI/custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/babul2015/ComfyUI-BABUL-KSampler.git
```

*(No extra `pip` dependencies required.)*

### Installation / Update
- **Git users:** Run `git pull` inside `ComfyUI/custom_nodes/ComfyUI-BABUL-KSampler` and restart ComfyUI (then hard-refresh your browser with `Ctrl + Shift + R` to load the new `web/` extension).
- **Manual users:** Download the release zip below, extract it into `ComfyUI/custom_nodes/`, restart ComfyUI, and hard-refresh your browser.

## Technical Notes & Compatibility

- **Minimum Steps for `turbo_cfg1`:** Because the first step preserves initial layout (`env = 0`) and the final step skips entropy/lookahead tails, `turbo_cfg1` requires at least **3–4+ steps** to have an effect.
- **Sampler Behavior:** Step-to-step state (`turbo_lookahead` and `ema_beta`) tracks changes in `sigma`. Single-evaluation-per-step samplers (`euler`, `dpmpp_2m`, `lcm`, `er_sde`) map 1:1 to steps; multi-evaluation samplers (`heun`, `dpm_2`, `dpmpp_2s_ancestral`) will also treat intermediate evaluations as state transitions.
- **`detail_sigma_shift`:** Scales the model's `timestep`/`sigma` argument inside `model_function_wrapper`, which shifts both conditioning sigma and effective step amplitude in mid-steps (`0.00` leaves the model wrapper unattached).
- **Upscaling:** Keep `BabulKSampler` modular—use `LatentUpscaleBy` or `VAEDecode -> ImageUpscaleWithModel -> VAEEncode` followed by a second `BabulKSampler` (`denoise = 0.35–0.45`) for second-pass refinement.

## Recommended Settings by Style

- **Photorealism & Typography (`MOSS-Image Turbo`, `Flux`, realistic `SDXL`):**
  - **`turbo_cfg1`:** `turbo_fft_boost = 1.05–1.08`, `turbo_lookahead = 0.06–0.08`, `active_sigma_max = 1.00`. For extra skin pores or fabric texture on overly smooth renders, try `micro_noise = 0.03–0.05` and `detail_sigma_shift = 0.04`.
  - **`cfg_guided`:** Default presets work well (`ols_alpha = 0.50`, `orthogonal_eta = 0.50`, `fft_detail_boost = 1.15`, `rescale_phi = 0.35`).

- **2D Anime, Cel-Shaded & Flat Vector Art:**
  - Clean line-art and flat-shaded styles rely on smooth, uniform color fills—strong high-frequency boosting or noise injection can add unwanted grain near edges.
  - **Recommended:** Keep `micro_noise = 0.00` and `detail_sigma_shift = 0.00`, reduce `turbo_fft_boost` to `1.00–1.02` (or in `cfg_guided`, set `fft_detail_boost = 1.00–1.05` while keeping `orthogonal_eta = 0.60–0.75` and `rescale_phi = 0.25` to prevent oversaturation), **or simply switch `babul_math` to `off`** for 100% built-in `KSampler` behavior.
