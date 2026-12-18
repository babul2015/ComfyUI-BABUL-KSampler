# ComfyUI-BABUL-KSampler

An enhanced **ComfyUI V3** (`comfy_api.latest`) node suite built to improve typography accuracy, micro-texture sharpness, atmospheric depth, VAE highlight headroom, and tonal/color stability across **CFG=1.0 Turbo/Flow** models (`MOSS-Image Turbo`, `Flux`, etc.) and **CFG>1.0** guided models (`SDXL`, `SD1.5`, `Pony`, `SD3.5`, video latents)—with **zero external `pip` dependencies**.
<p align="center"><img width="2688" height="1512" alt="ComfyUI-BABUL-Nodes" src="https://github.com/user-attachments/assets/4886eed6-e060-4cf3-827b-9489477ac57b" /></p>


## Visual Comparison (MOSS-Image Turbo · CFG 1.0, 12 Steps)

<p align="center">| Built-in KSampler | BABUL KSampler (`turbo_cfg1`) |
| :---: | :---: |
| <img width="381" height="202" alt="{C2DF6FCF-90B9-40F6-838F-27DB2AAE3E55}" src="https://github.com/user-attachments/assets/f8fb4ee1-b0a6-45a9-bc38-be75295f3214" /> | <img width="459" height="192" alt="{49AFE91B-72A3-410E-BB8F-EB3A07FD7CD4}" src="https://github.com/user-attachments/assets/776ed6aa-a007-483a-8502-7e5899e308eb" /> |
| *Garbled text ("MNISA"), softer textures* | *Clean "NVIDIA" text & sharper details* |

| `BABUL KSampler` | `BABUL KSampler (Mask)` — Mask Connected | `BABUL KSampler (Mask)` — Unconnected |
| :---: | :---: | :---: |
| ![BABUL KSampler](https://github.com/user-attachments/assets/b2e01409-d35b-4918-89d9-c1d045997926) | ![BABUL KSampler Mask Connected](https://github.com/user-attachments/assets/4232f31c-b739-4511-bdbe-6bf754a884e8) | ![BABUL KSampler Mask Unconnected](https://github.com/user-attachments/assets/38b75af1-c5d3-4bbc-96a3-66c08816971c) |
| *Standard node without mask clutter* | *`invert_mask` appears when wired* | *`invert_mask` stays hidden until wired* |</p>

---

## Node Suite Overview

| Node | Category | Purpose |
| :--- | :--- | :--- |
| **BABUL KSampler** | `BABUL/sampling` | V3 KSampler with `initial_noise`, `1x`-speed `babul_spectral_sde` solver, and `turbo_cfg1` / `cfg_guided` post-CFG math. Default settings delegate directly to stock `common_ksampler`. |
| **BABUL KSampler (Mask)** | `BABUL/sampling` | Same sampling engine with optional latent `mask` and dynamic `invert_mask` toggle (4D image & 5D video latents). |
| **BABUL KSampler (Advanced)** | `BABUL/sampling` | Multi-pass step-bounded sampler (`add_noise`, `start_at_step`, `end_at_step`, `return_with_leftover_noise`), optional `mask`, and full BABUL solver/spectral controls. |
| **BABUL VAE Decode (Bridge)** | `BABUL/image` | Headroom-preserving `float32` GPU VAE decode (`soft_shoulder`, `raw_unclamped`, `stock_clamp`) with C¹ highlight roll-off (`_PEAK_HEADROOM_CAP = 2.50`), single-pass L(LAB)-masked Self-Multiply & adaptive shadow lift, `CLIP_MASK`, and `RANGE_REPORT`. |
| **BABUL Lighting Mastering** | `BABUL/image` | Standalone pixel-space L(LAB)-masked Self-Multiply (`tonal_density`, `chroma_lock`) and adaptive `shadow_lift` for any `IMAGE` plate (`Load Image`, `VAEDecodeTiled`, upscaled plates, external decoders), with `LUMINOSITY_MASK`, optional `mask` / dynamic `invert_mask`, and internal `bypass`. |
| **BABUL DI Master Grade** | `BABUL/image` | *(Formerly `BABUL White Balance`)* Post-VAE Bradford LMS chromatic adaptation, OKLab vibrance/saturation with Gaussian skin protection, built-in analytical 3D Chebyshev DI Master Grade LUT toggle (no `.cube` file), optional mask, and internal `BYPASS` LED button. |
| **BABUL Shadow & Clarity** | `BABUL/image` | Post-VAE Guided-Filter backlit shadow recovery (with collapsible `SHADOW RECOVERY` LED toggle), active `highlights`, halo-free clarity (dehaze), shadow denoise, optional mask, and internal `BYPASS` LED button. |
<p align="center"><img width="1728" height="2304" alt="Gemini_Generated_Image" src="https://github.com/user-attachments/assets/814f3de9-1d2b-4537-8dc1-5b9a491b7b10" /></p>
<p align="center"><img width="1728" height="2304" alt="Gemini_Generated_Image_bdb361f1973e57ca" src="https://github.com/user-attachments/assets/8ceb69a9-c529-4ba0-a051-db8b36034aa0" /></p>

---

## Quick Decision Guide — What Should I Pick?

### 1. Initial Noise Profiles (`initial_noise`)

| Menu Option | Internal Slope ($\beta$) | What It Does & When to Pick It |
| :--- | :---: | :--- |
| **`Gaussian`** *(default)* | `0.00` | Standard ComfyUI starting noise (`prepare_noise` untouched). Best baseline for strict A/B comparisons. |
| **`Organic Texture`** | `+0.20` | Adds subtle low-to-mid frequency correlation for richer organic scene depth without breaking layout. |
| **`Soft Cinematic`** | `+0.35` | Encourages volumetric light feel, multi-plane depth, and smooth tonal transitions. |
| **`Fine Detail`** | `-0.50` | Shifts energy gently toward higher spatial frequencies for crisper water ripples, fabric, and micro-surface detail while staying faithful to the base composition. |
| **`Custom Spectral Slope`** | `-1.00` to `+0.60` | Continuous $\beta$ slider (`-0.60` to `+0.40` recommended; values above `+0.45` may alter composition on 128-ch Flow models). |


<p align="center"><img width="1728" height="2304" alt="Gemini_Generated_Image_cae3633f16c41ca7" src="https://github.com/user-attachments/assets/e6dd8637-8dae-4208-8129-ecb782b1a83b" />
</p>

### 2. Core Modules & LED Controls at a Glance
- **`babul_math`:** Pick **`turbo_cfg1`** for `cfg = 1.0` single-pass models (`MOSS-Image Turbo`, `Flux` Turbo/Schnell); pick **`cfg_guided`** for `cfg > 1.0` models (`SDXL`, `SD1.5`, `SD3.5`); leave **`off`** for stock ComfyUI guidance.
- **`custom_solver`:** Pick **`babul_spectral_sde`** for `1x`-speed 2nd-order multistep sampling with frequency-locked (`spectral_cutoff`) stochasticity—adds organic pores/hair/fabric without shifting pose or layout.
- **`BABUL VAE Decode (Bridge)` vs. `BABUL Lighting Mastering`:** Pick **`BABUL VAE Decode (Bridge)`** directly after sampling to preserve `>1.0` VAE highlight headroom and master in a single GPU pass; pick **`BABUL Lighting Mastering`** when working from an existing `IMAGE` (`Load Image`, `VAEDecodeTiled`, upscaled plates, or external decoders) or when you need selective `mask` / `invert_mask` blending and internal `bypass`.
- **Image Node LED Controls (`BABUL DI Master Grade` & `BABUL Shadow & Clarity`):**
  - LEDs blink **only when an active state affects the output** (`OFF` indicators stay steady with zero background canvas redraws):
  - **`BYPASS ON / OFF`:** Blinking warm yellow-white LED when bypassed (zero-cost passthrough keeping the node solid and opaque instead of ComfyUI's transparent pink overlay); pauses sub-LED blinking while bypassed. `BABUL Lighting Mastering` also provides an internal `bypass` toggle keeping the node opaque.
  - **`DI MASTER GRADE ON / OFF`:** Applies the closed-form 8th-degree 3D Chebyshev polynomial color grade directly in pure PyTorch (blinking green when `ON`, steady red when `OFF`).
  - **`SHADOW RECOVERY ON / OFF`:** Toggles backlit shadow lifting and dynamically collapses/expands the `shadow_recovery` slider (blinking blue when `ON`, steady red when `OFF`).

### 3. Headroom Decode & Tonal Mask Modes (`tonemap_mode` / `mask_mode`)

| Setting | Option | What It Does |
| :--- | :--- | :--- |
| **`tonemap_mode`** *(Bridge)* | **`soft_shoulder`** *(default)* | Clamps `<0.0` to `0.0` and applies a C¹ roll-off above `shoulder_knee` (`0.85` default; peak capped at `2.50`) so `>1.0` headroom compresses smoothly into `[0, 1]`. |
| **`tonemap_mode`** *(Bridge)* | **`stock_clamp`** | Standard hard `[0, 1]` clamp. |
| **`tonemap_mode`** *(Bridge)* | **`raw_unclamped`** | Preserves raw decoded floats (disable `enable_mastering` to inspect or pass unclipped `>1.0` values downstream). |
| **`mask_mode`** *(Bridge & Lighting)* | **`luminosity_lab_norm`** *(default)* | Tail-normalized CIE L* `[0, 1]` (matches `ImageToMask`). |
| **`mask_mode`** *(Bridge & Lighting)* | **`luminosity_lab`** | Raw CIE L* (also used as the mastering gate). |
| **`mask_mode`** *(Bridge & Lighting)* | **`luminosity_inverted`** | `1 - normalized L*`. |
| **`mask_mode`** *(Bridge & Lighting)* | **`highlight_clip`** | Highlight clip mask for pixels `>= clip_threshold` (`0.95` default, range `0.90–1.05`). |

---

## Releases & Parameter Guides

Full technical derivations, formulas, benchmarks, and parameter deep dives are documented per release (**[Latest Release](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/latest)**):

| Version | Highlights & Deep-Dive Guides |
| :---: | :--- |
| **[v3.0.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v3.0.0)** | <p align="center"><img height="250" alt="{v3.0.0 - BABUL VAE Decode (Bridge) & BABUL Lighting Mastering}" src="https://github.com/user-attachments/assets/90046472-3e0d-4227-9ecb-96756a666e68" /></p>**`BABUL VAE Decode (Bridge)` & `BABUL Lighting Mastering`** — *Read the [v3.0.0 Release Notes](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v3.0.0): thread-safe unclamped `vae.process_output` probing & restoration, C¹ `soft_shoulder` headroom recovery (`_PEAK_HEADROOM_CAP = 2.50`), `RANGE_REPORT` telemetry, L(LAB)-masked Self-Multiply (`tonal_density`, `chroma_lock`), adaptive `shadow_lift`, and pixel-space `mask` / `invert_mask` mastering.* |
| **[v2.5.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.5.0)** | <img width="1103" height="372" alt="{50831B8E-37B5-438A-8135-FE11B73F87E5}" src="https://github.com/user-attachments/assets/9da5855e-ad8f-4a66-857b-aa1c1ae913da" />**`BABUL KSampler (Advanced)`, Fractional Initial Noise, `BABUL DI Master Grade` & Smart LED Controls** — *Read the [v2.5.0 Math & Spectral Slope Guide](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.5.0): Parseval normalization $H(q) = (q^2 + 1)^{-\beta/4}$, why $+0.35$ unlocks volumetric depth while $+1.0$ breaks 128-ch Flow latents, pure-PyTorch 3D Chebyshev DI grading, `NestedTensor` handling, and multi-pass `leftover_noise` workflows.* |
| **[v2.4.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.4.0)** | **`babul_spectral_sde` Custom Solver (`1x` Speed, FFT Noise Shaping)** — *Read the [v2.4.0 Solver Deep Dive](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.4.0#parameter-guide-custom_solver-settings-explained): how Flow AB2 / DPM-Solver++ 2M + `spectral_cutoff` locks coarse anatomy while injecting organic fine texture.* |
| **[v2.3.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.3.0)** | **`BABUL Shadow & Clarity` (`highlights` & Guided Filter)** — *Read the [v2.3.0 Tonemapping Guide](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.3.0): asymmetric backlit shadow lift, active `highlights` recovery, halo-free local contrast, and C¹ highlight shoulder protection—no `.pth` model required.* |
| **[v2.1.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.1.0)** | **`BABUL White Balance` (Bradford LMS + OKLab)** — *Read the [v2.1.0 Color Science Guide](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.1.0): Mired/Duv chromatic adaptation, Rec.709 luminance lock, Gaussian skin-tone protection, and gamut-preserving vibrance (evolved into `BABUL DI Master Grade` in `v2.5.0`).* |
| **[v2.0.0](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.0.0)** | **`BABUL KSampler (Mask)` & Dynamic Mask UI** — *Read the [v2.0.0 Masking Guide](https://github.com/babul2015/ComfyUI-BABUL-KSampler/releases/tag/v2.0.0): latent inpainting for 4D images and 5D videos with dynamic `invert_mask` wiring.* |

---

## Features

- **`turbo_cfg1` Mode (for `cfg = 1.0` single-pass models):**
  - **Band-Pass 2D rFFT2 Boost (`turbo_fft_boost`):** Amplifies mid-to-high spatial frequencies in latent space while locking channel means to prevent DC drift and Nyquist corner artifacts.
  - **x0 Trajectory Extrapolation (`turbo_lookahead`):** Reduces first-order Euler lag using consecutive step `x0` differences.
  - **Schedule Window (`active_sigma_max`):** Uses `sample_sigmas` progress so shifted Flow schedules (`shift = 3/5`) and partial `denoise < 1.0` passes stay aligned.
  - **Mid-Step Deterministic Entropy (`micro_noise`):** Injects zero-mean deterministic noise only in mid-steps (strictly disabled on the final step).
  - **Detail Sigma Shift (`detail_sigma_shift`):** Detail Daemon–style mid-step sigma and effective step amplitude adjustment (`0.00` = disabled).

- **`cfg_guided` Mode (for `cfg > 1.0` models):**
  - **Noise-Space OLS Scaling (`ols_alpha`):** Least-squares alignment of `uncond` scaling in `x - denoised` noise/velocity space.
  - **Step-Windowed Normalized EMA (`ema_beta`):** Smooths step-to-step guidance jitter; linearly tapers from 25% to 5% remaining steps and disables below 5% to preserve crisp final details.
  - **Orthogonal Projection (`orthogonal_eta`):** Dampens parallel guidance components that cause oversaturation while keeping structural/detail directions intact.
  - **Band-Pass 2D rFFT2 Boost (`fft_detail_boost`) & Relative RMS Cap (`rms_ratio`):** Enhances detail bands safely (channel-wise for Flow models, global for EPS/V-Pred).
  - **Mean-Preserving RescaleCFG (`rescale_phi`):** Balances standard deviation in `denoised / x0` space around the channel mean to prevent brightness/color drift.

- **Headroom Decode & GPU Lighting Mastering (`BABUL VAE Decode (Bridge)` / `BABUL Lighting Mastering`):**
  - **Thread-Safe Unclamped VAE Decode (`keep_headroom`):** Probes `vae.process_output` under `_VAE_PATCH_LOCK` (supporting both `[-1, 1] -> [0, 1]` and `[0, 1]` identity normalization in-place), drops only the final clamp, leaves custom/already-unclamped transforms untouched, and always restores the original callable in `finally`.
  - **Highlight Headroom Protection (`soft_shoulder`):** Smooth C¹ roll-off above `shoulder_knee` (`0.50–0.98`) with `_PEAK_HEADROOM_CAP = 2.50` to prevent extreme single-pixel VAE spikes from over-compressing normal highlights.
  - **L(LAB)-Masked Self-Multiply & Adaptive Shadow Lift:** Single-pass `float32` GPU tonal density (`tonal_density`, default `0.50`), linear chroma ratio preservation (`chroma_lock`, default `0.00`), and adaptive shadow brightness lift (`shadow_lift`, default `0.30` = `1.30x`).
  - **Diagnostic Telemetry & Flexible Routing:** `BABUL VAE Decode (Bridge)` outputs `CLIP_MASK` and `RANGE_REPORT` (`raw=[min, max]`, `<0%`, `>1%`, active settings, and detected VAE transform); `BABUL Lighting Mastering` brings the same mastering math to any `IMAGE` plate with optional `mask`, dynamic `invert_mask`, and internal `bypass`.

- **Default Stock Parity (`off` + `use_sampler_name` + `Gaussian`):**
  - Bypasses all custom solvers, FFT shaping, and guidance patches, delegating directly to ComfyUI's stock `nodes.common_ksampler`.

---

## Mask Conventions, Multimodal & Technical Notes

- **Image Latent Masks:** Accepts `[H, W]`, `[B, H, W]`, `[B, 1, H, W]`, `[B, H, W, 1]`, or 4D RGB/RGBA masks. White (`1.0`) denoises/edits; black (`0.0`) preserves.
- **Video Latent Masks (5D):** Accepts `[H, W]`, `[B, H, W]`, `[T, H, W]`, `[B, 1, H, W]`, `[B, T, H, W]`, `[T, 1, H, W]` (single-video batch), or channel-first `[B, 1, T, H, W]`.
- **Multimodal `NestedTensor` Latents:** Validated cleanly via `.unbind()`. `babul_math` and `babul_spectral_sde` are blocked on `NestedTensor` (`off` / `use_sampler_name` required), and non-`Gaussian` `initial_noise` logs a warning and falls back to standard `Gaussian` noise.
- **`BABUL VAE Decode (Bridge)` 5D Video, Raw Inspection & Alpha:** Accepts 4D `[B, H, W, C]` and 5D video outputs (`[B, T, H, W, C]` and `[B, C, T, H, W]`, warning if ambiguous), sanitizes non-finite values with `torch.nan_to_num`, and preserves alpha/extra channels beyond RGB. To pass unclipped `>1.0` floats downstream, use `tonemap_mode = raw_unclamped` with `enable_mastering = False`.
- **`BABUL Lighting Mastering` Pixel-Space Behavior:** Expects non-empty `[B, H, W, C]` tensors (`C >= 3`), computes in `float32`, restores original `image.dtype`, and preserves alpha/extra channels. Passes unclipped `raw_rgb` into `_build_tonal_masks` (so `highlight_clip` can detect values `>= clip_threshold` even above `1.0`) while clamping the working RGB plate to `[0, 1]`. Fast-paths unchanged output when `bypass = True` or both `tonal_density` and `shadow_lift` are `<= _EPS`, while still returning `LUMINOSITY_MASK`.
- **Sampler Behavior:** `turbo_lookahead` and `ema_beta` are automatically disabled on multi-evaluation / adaptive samplers (`heun`, `dpm_2`, `dpmpp_2s_ancestral`, `dpmpp_sde`, `dpm_adaptive`, `restart`, etc.) while keeping all other features active.
- **Minimum Steps for `turbo_cfg1`:** Because the first step preserves initial layout (`env = 0`) and the final step skips entropy/lookahead tails, `turbo_cfg1` requires at least **3–4+ steps** to have an effect.
- **`detail_sigma_shift`:** Scales the model's `timestep`/`sigma` argument inside `model_function_wrapper` during mid-steps (`0.00` leaves the wrapper unattached).
- **Upscaling:** Keep BABUL nodes modular—use `LatentUpscaleBy` or `VAEDecode -> ImageUpscaleWithModel -> VAEEncode` followed by a second pass (`denoise = 0.35–0.45` or `BABUL KSampler (Advanced)` with `add_noise = "disable"`).

---

## Recommended Settings by Style

- **Photorealism & Typography (`MOSS-Image Turbo`, `Flux`, realistic `SDXL`):**
  - **`initial_noise`:** `Gaussian` for strict fidelity, **`Organic Texture` (`+0.20`)** or **`Soft Cinematic` (`+0.35`)** for volumetric depth, **`Fine Detail` (`-0.50`)** for crisp surface textures.
  - **`turbo_cfg1`:** `turbo_fft_boost = 1.05–1.08`, `turbo_lookahead = 0.06–0.08`, `active_sigma_max = 1.00`. For extra skin pores or fabric texture on overly smooth renders, try `micro_noise = 0.03–0.05` and `detail_sigma_shift = 0.04`.
  - **`cfg_guided`:** Default presets work well (`ols_alpha = 0.50`, `orthogonal_eta = 0.50`, `fft_detail_boost = 1.15`, `rescale_phi = 0.35`).
  - **Post-VAE Headroom & Lighting:** Use **`BABUL VAE Decode (Bridge)`** with defaults (`keep_headroom = True`, `tonemap_mode = soft_shoulder`, `shoulder_knee = 0.85`, `tonal_density = 0.50`, `shadow_lift = 0.30`). Raise `chroma_lock` above `0.00` if you want density compression to preserve original linear chroma ratios rather than standard RGB Self-Multiply, or toggle `enable_mastering = False` to inspect `RANGE_REPORT` and raw headroom first.

- **2D Anime, Cel-Shaded & Flat Vector Art:**
  - Clean line-art and flat-shaded styles rely on uniform color fills—strong high-frequency boosting or noise injection can add unwanted grain near edges.
  - **Recommended:** Keep `initial_noise = Gaussian`, `micro_noise = 0.00`, and `detail_sigma_shift = 0.00`, reduce `turbo_fft_boost` to `1.00–1.02` (or in `cfg_guided`, set `fft_detail_boost = 1.00–1.05` while keeping `orthogonal_eta = 0.60–0.75` and `rescale_phi = 0.25` to prevent oversaturation), **or simply leave `babul_math` set to `off`**.

---

## Installation & Updating

Clone this repository into your `ComfyUI/custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone [https://github.com/babul2015/ComfyUI-BABUL-KSampler.git](https://github.com/babul2015/ComfyUI-BABUL-KSampler.git)
```

*(No extra `pip` dependencies required.)*

- **Git users:** Run `git pull` inside `ComfyUI/custom_nodes/ComfyUI-BABUL-KSampler` and restart ComfyUI (then hard-refresh your browser with `Ctrl + Shift + R` to reload `web/babul_ksampler.js`).
- **Manual update (pre-v2.5.0 → v2.5.0+ / v3.0.0):** Delete the legacy `nodes.py` file, extract the new files (ensuring the `nodes/` directory is present), restart ComfyUI, and hard-refresh your browser (`Ctrl + Shift + R`).

## Development Checks

```bash
python -m compileall -q __init__.py nodes
node --check web/babul_ksampler.js
```
