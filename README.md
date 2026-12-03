\# ComfyUI-BABUL-KSampler



An enhanced \*\*ComfyUI V3\*\* (`comfy\_api.latest`) `KSampler` node designed to improve typography accuracy, fine texture sharpness, and color/contrast stability across both \*\*CFG=1.0 Turbo/Flow\*\* models (`MOSS-Image Turbo`, `Flux`, etc.) and \*\*CFG>1.0\*\* guided models (`SDXL`, `SD1.5`, `Pony`, `SD3.5`, video models).



\## Features



\- \*\*`turbo\_cfg1` Mode (for `cfg = 1.0` single-pass models):\*\*

&#x20; - \*\*Band-Pass 2D FFT Boost (`turbo\_fft\_boost`):\*\* Amplifies mid-to-high spatial frequencies in latent space while suppressing DC drift and Nyquist corner grid artifacts.

&#x20; - \*\*x0 Trajectory Extrapolation (`turbo\_lookahead`):\*\* Reduces first-order Euler lag using consecutive step $x\_0$ differences.

&#x20; - \*\*Schedule Window (`active\_sigma\_max`):\*\* Uses `sample\_sigmas` progress so shifted Flow schedules (`shift=3/5`) and partial `denoise < 1.0` passes stay aligned.

&#x20; - \*\*Mid-Step Deterministic Entropy (`micro\_noise`):\*\* Injects zero-mean deterministic noise only in mid-steps (strictly disabled on the final step).

&#x20; - \*\*Detail Sigma Shift (`detail\_sigma\_shift`):\*\* Detail Daemon–style mid-step sigma and effective step amplitude adjustment (`0.00` = disabled).



\- \*\*`cfg\_guided` Mode (for `cfg > 1.0` models):\*\*

&#x20; - \*\*Noise-Space OLS Scaling (`ols\_alpha`):\*\* Least-squares alignment of `uncond` scaling in `x - denoised` noise/velocity space.

&#x20; - \*\*Step-Windowed Normalized EMA (`ema\_beta`):\*\* Smooths step-to-step guidance jitter; linearly tapers from 25% to 5% remaining steps and disables below 5% to preserve crisp final details.

&#x20; - \*\*Orthogonal Projection (`orthogonal\_eta`):\*\* Dampens parallel guidance components that cause oversaturation while keeping structural/detail directions intact.

&#x20; - \*\*Band-Pass 2D FFT Boost (`fft\_detail\_boost`) \& Relative RMS Cap (`rms\_ratio`):\*\* Enhances detail bands safely (channel-wise for Flow models, global for EPS/V-Pred).

&#x20; - \*\*Mean-Preserving RescaleCFG (`rescale\_phi`):\*\* Balances standard deviation in `denoised / x0` space around the channel mean to prevent brightness/color drift.



\- \*\*`off` Mode:\*\*

&#x20; - Bypasses all patching and runs identically to ComfyUI's built-in `KSampler` for exact A/B comparisons.



\## Installation



Clone this repository into your `ComfyUI/custom\_nodes` directory and restart ComfyUI:



```bash

cd ComfyUI/custom\_nodes

git clone https://github.com/babul2015/ComfyUI-BABUL-KSampler.git

