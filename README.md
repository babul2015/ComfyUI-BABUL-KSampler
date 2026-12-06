# ComfyUI-BABUL-KSampler

An enhanced **ComfyUI V3** (`comfy_api.latest`) `KSampler` node designed to improve typography accuracy, fine texture sharpness, and color/contrast stability across both **CFG=1.0 Turbo/Flow** models (`MOSS-Image Turbo`, `Flux`, etc.) and **CFG>1.0** guided models (`SDXL`, `SD1.5`, `Pony`, `SD3.5`, video models).

## Visual Comparison (MOSS-Image Turbo · CFG 1.0, 12 Steps)

| Built-in KSampler | Built-in BABUL-KSampler (`turbo_cfg1`) |
| :---: | :---: |
| <img width="381" height="202" alt="{C2DF6FCF-90B9-40F6-838F-27DB2AAE3E55}" src="https://github.com/user-attachments/assets/f8fb4ee1-b0a6-45a9-bc38-be75295f3214" /> | <img width="459" height="192" alt="{49AFE91B-72A3-410E-BB8F-EB3A07FD7CD4}" src="https://github.com/user-attachments/assets/776ed6aa-a007-483a-8502-7e5899e308eb" /> |
| *Garbled text ("MNISA"), softer textures* | *Clean "NVIDIA" text & sharper details* |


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
 
## What's New in v2.0.0

### New Node: `BABUL KSampler (Mask)`
Added a dedicated masked / inpainting variant alongside the original `BABUL KSampler` so existing workflows remain 100% untouched and clutter-free.

- **Latent Masking (`mask`):** Connects directly to any standard ComfyUI `MASK` output (`LoadImage`, MaskEditor, `SAM2`, etc.) to denoise only the masked region (`white = 1.0`) while leaving unmasked areas untouched (`black = 0.0`).
- **Dynamic UI (`invert_mask`):** Powered by `web/babul_ksampler.js` (`WEB_DIRECTORY`), the `invert_mask` toggle stays hidden until a `MASK` wire is connected and automatically disappears when disconnected.
- **4D & 5D Latent Support:** Handles both standard 4D image latents and 5D video latents cleanly without mutating upstream latent dictionaries.
- **1:1 Vanilla Guarantee:** The original `BABUL KSampler` and `babul_math = off` mode remain bit-for-bit aligned with ComfyUI's built-in `KSampler` bypass.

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
