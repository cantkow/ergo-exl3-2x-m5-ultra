# Quantizing Amazon Ergo (1.1T / 55B Active) from BF16 to EXL3 `mul1` 5.0 bpw on a Single RTX 5090

This document records the complete scientific methodology, mathematical formulation, hardware telemetry, per-layer error dynamics, operational lessons, and reproducible scripts used to quantize [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (`2.06 TiB`, 64 layers, 1.1T total parameters) into **[`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)** (`678.26 GiB`, 65 shards) on a **single consumer NVIDIA GeForce RTX 5090 (32 GiB VRAM)**.

---

## 1. Headline Quality Gate vs. `Amazon-FMR/Ergo-bf16` Gold

Evaluated in exact **FP64** over the full **262,144-token vocabulary** on **`65,472` strictly disjoint held-out next-token predictions** (`64 × 1,024` sequences across C4, Code, Technical, and Wiki, separated by a 10 KB gap from all calibration text):

| Metric | Official Amazon MXFP4 (`Amazon-FMR/Ergo`) | TFQ 3.00 bpw (`Ergo-TFQ-Balanced`) | **Our EXL3 `mul1` 5.0 bpw** | Margin vs. Official MXFP4 |
|---|---:|---:|---:|---|
| **Disk / Memory Footprint** | `583.1 GiB` | `426.4 GiB` | **`678.26 GiB`** | Fits 2× 512 GB M5 Ultra (~339 GiB/Mac) |
| **Overall Forward KL** | `0.0270` | `0.0304` | **`0.00530`** | **5.09× lower KL** |
| **Overall Reverse KL** | — | — | **`0.00528`** | Symmetric / near-lossless |
| **Top-1 Token Agreement** | `95.87%` | `95.89%` | **`97.25%`** | **+1.38 pp** (33.4% fewer Top-1 flips) |
| **Top-5 Token Agreement** | — | — | **`99.992%`** | Virtually lossless |
| **Perplexity (BF16 Gold → Quant)** | — | — | **`5.5434 → 5.5445`** | **`+0.019%` ΔPPL** |

### Per-Domain Held-Out Breakdown (`16,368` tokens per domain)

| Domain | Forward KL | Reverse KL | Top-1 Agreement | Top-5 Agreement | PPL Gold | PPL Quant | ΔPPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Code** | `0.00326` | `0.00316` | **`98.72%`** | `99.994%` | `1.8053` | `1.8074` | `+0.113%` |
| **Technical** | `0.00471` | `0.00470` | `97.09%` | `99.994%` | `9.5637` | `9.5588` | `-0.052%` |
| **Wiki** | `0.00568` | `0.00569` | `97.26%` | **`100.000%`** | `4.7508` | `4.7473` | `-0.075%` |
| **C4** | `0.00755` | `0.00758` | `95.93%` | `99.982%` | `11.5126` | `11.5227` | `+0.088%` |

Raw machine-readable report: [`evidence/eval_report.json`](evidence/eval_report.json).

---

## 2. Hardware, Software & Streaming Memory Architecture

Quantizing a `2.06 TiB` BF16 checkpoint on a single **32 GiB VRAM / 123 GiB host RAM** workstation works because `Amazon-FMR/Ergo-bf16` stores **exactly one transformer layer per safetensors shard** (`model-00003` through `model-00065`, `~34.6 GB` each), with embeddings + final norm + LM head in `model-00001` (`12.0 GiB`) and dense `L00` in `model-00002` (`1.28 GiB`).

### Quantization Workstation (`agent.local`)
- **GPU:** NVIDIA GeForce RTX 5090 (`32,607 MiB` VRAM, driver `615.71.09`)
- **CPU:** AMD Ryzen 9 9950X3D (16 cores / 32 threads)
- **Host RAM:** `123 GiB` DDR5
- **Storage:** `8 TB` NVMe (`/mnt/nvme8tb`, `3.8 TB` free at start)
- **OS / Stack:** Ubuntu 24.04 (`Linux 7.0.0-43-generic`), Python `3.12.3`, PyTorch `2.11.0+cu130` (CUDA `13.0`), **`exllamav3 v1.7.0`** (`exllamav3_ext` CUDA kernels)

### Peak Memory & Disk Envelope
- **Host RAM (steady-state):**
  - `cal_res` (`[256, 2048, 8192]` FP32): `16.0 GiB`
  - `eval_res_bf16` + `eval_res_q` (`2 × [64, 1024, 8192]` FP32): `4.0 GiB`
  - Current layer BF16 shard loaded on CPU: `~34.6 GiB`
  - Assembled output EXL3 shard on CPU (`~10.55 GiB`) + transient buffers: `< 65 GiB` total peak RSS (well inside `123 GiB`).
- **GPU VRAM (steady-state):** `< 8 GiB` during attention/expert quantization (one expert's `[8192, 4096]` + `[4096, 8192]` + `[8192, 8192]` FP32 Hessian = `256 MiB` at a time); `< 3 GiB` during final FP64 KL evaluation by streaming the `[262144, 8192]` BF16 LM head in two halves of `131,072` rows (`2.0 GiB` per half) and evaluating 64 token positions per chunk.
- **Disk:** Rolling input shard cache (`1–5` shards = `35–170 GiB`, auto-deleted after each layer's checkpoint is atomically committed) + `21 GiB` resume state (`cal_res.pt`, `eval_res_bf16.pt`, `eval_res_q.pt`, `datasets.pt`, `progress.json`) + `678.26 GiB` final output.

---

## 3. Mathematical Formulation & Precision Policy

### Precision Boundary
- **Quantized to EXL3 `mul1` 5.0 bpw (`1,082.3B` parameters, `32,256` matrices):**
  - Layers `L01–L63` routed MoE experts: `256` experts/layer × (`feed_forward.up_proj` `[8192, 4096]` + `feed_forward.down_proj` `[4096, 8192]`).
  - Packed per expert as `<prefix>.{e}.{trellis,suh,svh,mul1}` with `trellis` shape `[K/16, N/16, 80]` (`int16`, `16 × 5.0 = 80` words per `16×16` tile), `suh`/`svh` (`float16`), and `mul1` codebook marker (`int32`).
- **Kept 100% untouched in native BF16 / FP32 (`47.5 GiB`):**
  - `tok_embeddings.weight` (`FP32`), `output.weight` (`BF16`), `norm.weight` (`FP32`), all `64` attention blocks (`wqkv`, `wo`, `q_norm`, `k_norm`), `L00` dense MLP (`up`, `down`), all `63` shared experts (`shared_up_proj`, `shared_down_proj`, `shared_expert_output_norm`), all `63` routers (`gate_kernel`, `router_bias`), all `63 × 256` per-expert output RMSNorm scales, and all `128` post-branch norms + spherical residual scales.

### Exact Ergo Reference Math (`quant/ergo_math.py`)
Calibration and held-out hidden states are propagated using exact Ergo reference rounding matching TensorFold's native Metal engine:
- FP32 residual stream with `rms_norm_eps = 1e-12`
- Spherical residual update: $\text{res}' = \sigma(s)\,\text{RMSNorm}(\text{branch}) + \sqrt{1 - \sigma(s)^2}\,\text{res}$ (using the numerically stable $\sigma(s)\sqrt{2e^{-s}+e^{-2s}}$ branch for $s \ge 1$)
- 3:1 hybrid attention: local `512`-token causal sliding window with FP64→FP32 interleaved RoPE ($\theta = 10^6$) on `(li + 1) % 4 != 0`, and global causal NoPE on layers `3, 7, 11, ..., 63`
- Sigmoid + bias top-8 routing with $2\sqrt{2} = 2.8284271247461903$ BF16-rounded weight scaling
- $\text{ReLU}^2$ activation and per-expert + shared output RMSNorm.

### Calibration vs. Held-Out Evaluation Split
- **Source corpus:** `exllamav3` standard 5-domain calibration corpus (`code`, `technical`, `wiki`, `c4`, `multilingual`).
- **Strict disjointness:** First `80%` of each file goes to calibration; a **`10,000`-character gap** is skipped so zero documents straddle the boundary; the final `20%` is reserved strictly for held-out evaluation.
- **Calibration set (`524,288` tokens):** `256` rows × `2,048` tokens — `8` rows (`cal_rows // 32`) of Ergo-formatted `<ctrl0>/<ctrl1>/<ctrl2>/<ctrl3>/<ctrl4>/<ctrl100>` reasoning & tool-call turns + `248` rows round-robin across the 5 domains.
- **Held-out eval set (`65,536` tokens / `65,472` next-token targets):** `64` rows × `1,024` tokens, evenly balanced (`16` rows / `16,368` targets each) across `code`, `technical`, `wiki`, and `c4`.

### Two-Stage Affinity-Weighted MoE Hessian Formulation (`quant/quantize_ergo_exl3.py`)
For each MoE layer `li ∈ [1..63]` and each routed expert `e ∈ [0..255]`:

1. **Stage 1 (`up_proj[e]` `[8192, 4096]`):**
   Let $T_e$ be the multiset of calibration tokens routed to expert $e$ with router weights $w_{t,e}$, and $H_{\text{shared}} = \frac{1}{N}\sum_{t=1}^{N} x_t^\top x_t$ be the layer-wide pre-FFN second moment. We form the affinity-weighted, background-regularized Hessian:
   $$H_{\text{up}}^{(e)} = \sum_{t \in T_e} w_{t,e}\, x_t^\top x_t + \epsilon \left(\sum_{t \in T_e} w_{t,e}\right) H_{\text{shared}}, \qquad \epsilon = 0.01$$
   Then `quantize_exl3` runs Hadamard rotation + LDLQ + 65,536-state trellis Viterbi (`K = 5`, `mul1 = True`, `apply_out_scales = True`, `sigma_reg = 0.025`, deterministic seed `li * 1024 + e * 2`) and returns both the packed tensors and the exact dequantized weight $W_{\text{up},q}^{(e)}$.

2. **Stage 2 (`down_proj[e]` `[4096, 8192]` — Post-Quantization Hessian):**
   Instead of calibrating `down_proj` against ideal BF16 intermediate activations, we pass expert $e$'s routed tokens through the **already-quantized** $W_{\text{up},q}^{(e)}$:
   $$h_{t,q} = \text{BF16}\!\left(\text{ReLU}(x_t W_{\text{up},q}^{(e)})^2\right)$$
   and accumulate:
   $$H_{\text{dn}}^{(e)} = \sum_{t \in T_e} w_{t,e}\, h_{t,q}^\top h_{t,q} + \epsilon \left(\sum_{t \in T_e} w_{t,e}\right) H_{\text{bg}}^{(e)}$$
   where $H_{\text{bg}}^{(e)}$ is computed from `4,096` uniformly strided layer inputs through $W_{\text{up},q}^{(e)}$ to keep rare/dead $\text{ReLU}^2$ channels well-conditioned. `quantize_exl3` then quantizes `down_proj[e]` with seed `li * 1024 + e * 2 + 1`.

3. **Three Parallel Residual Tracks in One Pass:**
   After all 256 experts of layer `li` are quantized, `cal_res` and `eval_res_q` advance through `(W_up_q, W_dn_q)` (so every subsequent layer calibrates on the true quantized activation distribution!), while `eval_res_bf16` advances through the untouched `(W_up_bf16, W_dn_bf16)` weights — yielding exact layer-by-layer hidden-state drift and exact end-of-model FP64 KL against BF16 Gold without a second pass over the 2.06 TiB checkpoint.

---

## 4. Scientific Findings & Error Dynamics (`L00–L63`)

### Finding 1: Stage-2 Hessians + $\text{ReLU}^2$ Sparsity Make `down_proj` 3.4× More Accurate Than `up_proj`
Across all `63` MoE layers (`32,256` matrices):
- **`up_proj` layer-mean Hessian proxy error:** min `3.65e-6` (`L01`), median **`8.52e-5`**, max `1.26e-4` (`L53`); worst single expert across all 16,128 matrices: `1.60e-3` (`L56`).
- **`down_proj` layer-mean Hessian proxy error:** min `7.31e-6` (`L63`), median **`2.54e-5`**, max `5.59e-5` (`L20`); worst single expert across all 16,128 matrices: `2.04e-4` (`L08`).
- Conditioning `down_proj` on quantized $\text{ReLU}^2(x W_{\text{up},q})$ activations both compensates for `up_proj`'s quantization residual *and* exploits the strong sparsity of $\text{ReLU}^2$ in the 4,096-dim intermediate space.

### Finding 2: Mid-Stack MoE Routing Drift Plateaus — Then Contracts Dramatically at `L61–L63`
Tracking $\text{rel\_err}(\ell) = \|\text{eval\_res}_q^{(\ell)} - \text{eval\_res}_{\text{bf16}}^{(\ell)}\|_2 / \|\text{eval\_res}_{\text{bf16}}^{(\ell)}\|_2$ across all 64 layers revealed four distinct regimes:
1. **Early layers (`L01–L16`):** Smooth climb from `0.27%` to `5.37%`.
2. **Mid-stack routing divergence (`L17–L24`):** Jumps from `5.37%` to `31.73%` as tiny perturbations trigger occasional top-8-of-256 borderline expert swaps ("MoE butterfly effect").
3. **Spherical-residual plateau (`L28–L60`):** Remarkably stable across 33 consecutive layers (`33.81% → 36.6%` flat through `L50`, peaking at **`42.72%`** at `L59`). Ergo's spherical residual connection keeps the residual norm bounded and prevents compounding divergence.
4. **Final-layer manifold contraction (`L61 → L62 → L63`):** Hidden-state relative L2 error **collapses by 5×** across the last three layers:
   $$\text{L60: } 41.92\% \;\longrightarrow\; \text{L61: } 33.04\% \;\longrightarrow\; \text{L62: } 12.77\% \;\longrightarrow\; \text{L63: } \mathbf{8.55\%}$$
   At `L63`, `8.55%` relative L2 error corresponds to **~`99.63%` cosine similarity** with BF16 Gold — explaining why a `~40%` mid-stack hidden-state distance still produces `KL = 0.00530`, `Top-1 = 97.25%`, `Top-5 = 99.992%`, and `ΔPPL = +0.019%`.

---

## 5. Complete Per-Layer Telemetry (`L00–L63`)

Source: [`evidence/quant_5090/progress.json`](evidence/quant_5090/progress.json) (`40,441.3 s` = **`11.23 hours`** total pure RTX 5090 compute; MoE layer time min `628.1 s`, median `636.6 s`, mean `641.5 s`, max `747.7 s`; `~2.50 s/expert`).

| Layer | Attention | `up_proj` Mean Err | `up_proj` Max Err | `down_proj` Mean Err | `down_proj` Max Err | Eval Hidden Rel Err | Layer Compute (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `L00` | dense BF16 (untouched) | — | — | — | — | `0.00%` | `25.9` |
| `L01` | local RoPE | `3.65e-06` | `9.22e-06` | `2.09e-05` | `1.08e-04` | `0.27%` | `747.7` |
| `L02` | local RoPE | `7.17e-06` | `1.12e-05` | `3.32e-05` | `1.05e-04` | `0.64%` | `698.1` |
| `L03` | global NoPE | `9.56e-06` | `2.23e-05` | `1.88e-05` | `4.53e-05` | `0.69%` | `636.0` |
| `L04` | local RoPE | `1.03e-05` | `2.52e-05` | `2.54e-05` | `8.57e-05` | `0.63%` | `636.4` |
| `L05` | local RoPE | `1.23e-05` | `2.64e-05` | `2.55e-05` | `9.75e-05` | `0.77%` | `639.4` |
| `L06` | local RoPE | `1.55e-05` | `3.65e-05` | `2.75e-05` | `8.85e-05` | `0.89%` | `636.8` |
| `L07` | global NoPE | `1.80e-05` | `4.39e-05` | `2.58e-05` | `9.24e-05` | `0.98%` | `634.0` |
| `L08` | local RoPE | `1.82e-05` | `4.36e-05` | `2.49e-05` | `2.04e-04` | `1.41%` | `636.6` |
| `L09` | local RoPE | `1.94e-05` | `5.49e-05` | `2.89e-05` | `1.07e-04` | `1.93%` | `635.8` |
| `L10` | local RoPE | `1.97e-05` | `7.49e-05` | `2.68e-05` | `8.59e-05` | `2.26%` | `637.2` |
| `L11` | global NoPE | `2.14e-05` | `7.01e-05` | `2.48e-05` | `8.79e-05` | `3.91%` | `633.0` |
| `L12` | local RoPE | `2.21e-05` | `7.72e-05` | `2.82e-05` | `1.01e-04` | `3.32%` | `637.2` |
| `L13` | local RoPE | `2.10e-05` | `5.90e-05` | `3.13e-05` | `9.95e-05` | `4.51%` | `636.1` |
| `L14` | local RoPE | `2.22e-05` | `5.22e-05` | `3.36e-05` | `9.80e-05` | `4.62%` | `636.6` |
| `L15` | global NoPE | `2.55e-05` | `7.03e-05` | `3.83e-05` | `1.33e-04` | `4.56%` | `633.4` |
| `L16` | local RoPE | `2.82e-05` | `6.72e-05` | `3.94e-05` | `1.35e-04` | `5.37%` | `636.6` |
| `L17` | local RoPE | `3.25e-05` | `6.95e-05` | `5.05e-05` | `1.46e-04` | `8.86%` | `632.5` |
| `L18` | local RoPE | `3.77e-05` | `9.42e-05` | `5.10e-05` | `1.69e-04` | `7.95%` | `628.9` |
| `L19` | global NoPE | `4.53e-05` | `1.48e-04` | `5.21e-05` | `1.33e-04` | `17.02%` | `628.1` |
| `L20` | local RoPE | `5.52e-05` | `1.43e-04` | `5.59e-05` | `1.54e-04` | `19.56%` | `630.4` |
| `L21` | local RoPE | `6.24e-05` | `1.55e-04` | `5.56e-05` | `1.61e-04` | `22.06%` | `628.8` |
| `L22` | local RoPE | `6.34e-05` | `1.34e-04` | `5.31e-05` | `1.52e-04` | `19.59%` | `631.6` |
| `L23` | global NoPE | `6.00e-05` | `1.77e-04` | `4.70e-05` | `1.08e-04` | `30.98%` | `628.6` |
| `L24` | local RoPE | `6.57e-05` | `1.54e-04` | `5.05e-05` | `1.48e-04` | `31.73%` | `628.1` |
| `L25` | local RoPE | `6.43e-05` | `1.40e-04` | `4.03e-05` | `1.57e-04` | `29.43%` | `630.4` |
| `L26` | local RoPE | `6.67e-05` | `1.40e-04` | `3.68e-05` | `1.54e-04` | `25.17%` | `656.6` |
| `L27` | global NoPE | `7.25e-05` | `1.68e-04` | `3.18e-05` | `1.54e-04` | `30.25%` | `634.1` |
| `L28` | local RoPE | `7.41e-05` | `1.73e-04` | `3.24e-05` | `1.21e-04` | `33.81%` | `636.3` |
| `L29` | local RoPE | `7.53e-05` | `1.52e-04` | `3.21e-05` | `1.35e-04` | `32.54%` | `636.7` |
| `L30` | local RoPE | `8.52e-05` | `1.57e-04` | `3.14e-05` | `1.57e-04` | `30.91%` | `635.7` |
| `L31` | global NoPE | `8.03e-05` | `1.71e-04` | `2.52e-05` | `1.36e-04` | `33.60%` | `633.8` |
| `L32` | local RoPE | `8.70e-05` | `1.94e-04` | `3.04e-05` | `1.62e-04` | `33.78%` | `637.1` |
| `L33` | local RoPE | `9.18e-05` | `1.72e-04` | `2.77e-05` | `1.37e-04` | `34.57%` | `635.5` |
| `L34` | local RoPE | `9.60e-05` | `2.26e-04` | `3.03e-05` | `1.44e-04` | `34.94%` | `638.0` |
| `L35` | global NoPE | `9.23e-05` | `1.76e-04` | `2.44e-05` | `1.26e-04` | `36.06%` | `633.2` |
| `L36` | local RoPE | `9.04e-05` | `1.68e-04` | `2.36e-05` | `1.47e-04` | `36.24%` | `637.3` |
| `L37` | local RoPE | `9.19e-05` | `1.90e-04` | `2.97e-05` | `1.21e-04` | `36.20%` | `636.4` |
| `L38` | local RoPE | `8.97e-05` | `1.99e-04` | `3.10e-05` | `1.10e-04` | `36.42%` | `637.7` |
| `L39` | global NoPE | `9.26e-05` | `1.69e-04` | `2.29e-05` | `8.97e-05` | `36.73%` | `631.5` |
| `L40` | local RoPE | `9.01e-05` | `1.78e-04` | `2.28e-05` | `1.00e-04` | `36.59%` | `637.5` |
| `L41` | local RoPE | `9.16e-05` | `1.81e-04` | `2.50e-05` | `8.45e-05` | `36.60%` | `637.4` |
| `L42` | local RoPE | `9.07e-05` | `1.79e-04` | `2.57e-05` | `1.10e-04` | `35.98%` | `646.2` |
| `L43` | global NoPE | `9.54e-05` | `1.95e-04` | `2.43e-05` | `9.61e-05` | `37.08%` | `644.7` |
| `L44` | local RoPE | `9.78e-05` | `2.06e-04` | `2.39e-05` | `8.24e-05` | `38.17%` | `739.0` |
| `L45` | local RoPE | `9.77e-05` | `1.91e-04` | `2.24e-05` | `7.94e-05` | `37.47%` | `651.9` |
| `L46` | local RoPE | `1.02e-04` | `2.04e-04` | `2.34e-05` | `7.80e-05` | `37.14%` | `640.6` |
| `L47` | global NoPE | `1.00e-04` | `1.95e-04` | `1.94e-05` | `6.30e-05` | `36.64%` | `644.8` |
| `L48` | local RoPE | `1.04e-04` | `2.06e-04` | `1.91e-05` | `5.71e-05` | `36.74%` | `638.6` |
| `L49` | local RoPE | `1.03e-04` | `2.59e-04` | `1.78e-05` | `6.08e-05` | `36.52%` | `636.7` |
| `L50` | local RoPE | `1.07e-04` | `2.40e-04` | `1.71e-05` | `6.36e-05` | `36.47%` | `640.3` |
| `L51` | global NoPE | `1.05e-04` | `2.62e-04` | `1.40e-05` | `5.09e-05` | `37.66%` | `634.0` |
| `L52` | local RoPE | `1.11e-04` | `2.45e-04` | `1.54e-05` | `5.46e-05` | `37.44%` | `658.0` |
| `L53` | local RoPE | `1.26e-04` | `6.61e-04` | `1.42e-05` | `4.67e-05` | `37.86%` | `640.5` |
| `L54` | local RoPE | `1.15e-04` | `3.91e-04` | `1.26e-05` | `5.55e-05` | `35.89%` | `643.7` |
| `L55` | global NoPE | `1.15e-04` | `2.81e-04` | `1.27e-05` | `5.29e-05` | `38.96%` | `636.8` |
| `L56` | local RoPE | `1.24e-04` | `1.60e-03` | `1.39e-05` | `7.30e-05` | `40.45%` | `649.2` |
| `L57` | local RoPE | `1.18e-04` | `4.10e-04` | `1.37e-05` | `7.30e-05` | `40.96%` | `645.9` |
| `L58` | local RoPE | `1.25e-04` | `4.28e-04` | `1.36e-05` | `8.02e-05` | `39.75%` | `641.1` |
| `L59` | global NoPE | `1.22e-04` | `4.92e-04` | `1.27e-05` | `7.87e-05` | `42.72%` | `632.9` |
| `L60` | local RoPE | `1.16e-04` | `6.03e-04` | `1.33e-05` | `1.24e-04` | `41.92%` | `635.1` |
| `L61` | local RoPE | `9.59e-05` | `4.97e-04` | `1.32e-05` | `7.57e-05` | `33.04%` | `635.5` |
| `L62` | local RoPE | `9.16e-05` | `2.62e-04` | `1.04e-05` | `1.24e-04` | `12.77%` | `637.4` |
| `L63` | global NoPE | `7.94e-05` | `2.60e-04` | `7.31e-06` | `5.80e-05` | `8.55%` | `629.8` |

---

## 6. Operational Telemetry & Lessons Learned

### Timeline & Compute vs. Network Breakdown
- **Start:** `2026-12-04 19:54:15 UTC` (datasets built)
- **`L01` written:** `2026-12-04 20:17:09 UTC`
- **HF Xet throttling incident (`L44`):** After pulling `~1.5 TB` of BF16 shards (`L00–L43`), `hf-xet` CAS downloads slowed to `~2.5–3 MB/s` overnight, leaving the RTX 5090 idle waiting on `model-00046`.
- **Fix (`2026-12-05 11:02 UTC`):** Deployed [`quant/prefetch_shards.sh`](quant/prefetch_shards.sh) (plain HTTPS `curl -L -C - --speed-limit 500000 --speed-time 30` with auto-resume into `shard_cache/`) + a 60-second stall watchdog (`evidence/quant_5090/watchdog.log`). Every remaining `34.6 GB` shard downloaded in `433–950 s`, keeping `2–5` shards cached ahead of the GPU; **`L44–L63` (20 layers) finished in `3h 38m` (`10.9 min/layer`)** with zero further GPU stalls.
- **`L63` written:** `2026-12-05 14:52:35 UTC`
- **FP64 262,144-vocab KL eval finished:** `2026-12-05 15:00:49 UTC` (`8m 14s`, `106–107 W` GPU)
- **`SHA256SUMS` finished (`678.26 GiB`):** `2026-12-05 15:10:53 UTC` (`10m 04s`)
- **Total wall-clock:** `19h 16m` (**`11.23 hr` GPU quant compute** + `0.31 hr` FP64 eval & SHA-256 + `~7.6 hr` overnight HF Xet wait).
- **GPU power profile (from [`evidence/quant_5090/watchdog.log`](evidence/quant_5090/watchdog.log)):** `420–513 W` during active EXL3 quantization (median `~474 W`), `106–107 W` during FP64 LM-head evaluation.

### Key Operational Takeaways for Future 1T+ Single-GPU Quantization Runs
1. **Per-layer atomic resume is mandatory:** Checkpointing `cal_res.pt`, `eval_res_bf16.pt`, `eval_res_q.pt`, and `progress.json` via atomic `os.replace` after every layer made recovering from overnight HF CDN stalls completely lossless.
2. **Don't rely solely on `hf-xet` for multi-TB pulls:** After ~1.5 TB of sequential pulls, plain HTTPS `curl -L -C -` with a `--speed-limit` watchdog recovered 15–25× faster throughput (`~35–80 MB/s`) than stuck Xet streams.
3. **Never judge an MoE quant by mid-stack L2 distance alone:** A `36–42%` hidden-state L2 difference at layers 30–59 looked alarming in isolation, but tracking the full BF16 vs. quant residual streams revealed the `L61–L63` contraction to `8.55%` and exact `0.00530` KL.

---

## 7. Archived Scripts & Reproduction

All scripts and logs from `agent.local` are archived in this recipe repository (with credentials excluded):
- [`quant/quantize_ergo_exl3.py`](quant/quantize_ergo_exl3.py) — streaming 64-layer quantizer, two-stage Hessian accumulator, and FP64 KL evaluator
- [`quant/ergo_math.py`](quant/ergo_math.py) — exact PyTorch Ergo reference implementation matching TensorFold Metal rounding
- [`quant/make_synth_ergo.py`](quant/make_synth_ergo.py) — synthetic mini-Ergo EXL3/MXFP4 checkpoint generator for engine parity testing
- [`quant/prefetch_shards.sh`](quant/prefetch_shards.sh) — resumable HTTPS shard prefetcher (`HF_TOKEN` from environment)
- [`evidence/quant_5090/progress.json`](evidence/quant_5090/progress.json) — machine-readable per-layer metrics (`L00–L63`)
- [`evidence/quant_5090/quantize.log`](evidence/quant_5090/quantize.log), [`prefetch.log`](evidence/quant_5090/prefetch.log), [`watchdog.log`](evidence/quant_5090/watchdog.log) — complete run logs

### Exact Reproduction Command
```bash
# 1. Smoke-test EXL3 mul1 packing on GPU
python3 quant/quantize_ergo_exl3.py --self-test --bits 5.0

# 2. Run full streaming 64-layer BF16 -> EXL3 mul1 5.0 bpw quantization + FP64 KL eval
export HF_TOKEN="<your-hf-token>"
python3 quant/quantize_ergo_exl3.py \
  --work-dir /path/to/run-5bpw \
  --bits 5.0 \
  --cal-rows 256 --cal-seq 2048 \
  --eval-rows 64 --eval-seq 1024 \
  --affinity-eps 0.01
```
