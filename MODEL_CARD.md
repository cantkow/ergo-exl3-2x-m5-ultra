---
base_model: Amazon-FMR/Ergo-bf16
base_model_relation: quantized
license: other
license_name: amazon-ergo-open-weight-license
license_link: LICENSE.md
tags:
  - exl3
  - quantized
  - moe
  - ergo
  - tensorfold
  - apple-silicon
  - metal
---

# Ergo-EXL3-5.0bpw (`mul1` Codebook)

Hessian-calibrated **EXL3 (`mul1` codebook, 5.0 bpw)** quantization of raw [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (`2.06 TiB`, 1.1T total / 55B active parameters, 64 layers, 256 routed experts + shared expert, 1M context), converted on a **single consumer NVIDIA GeForce RTX 5090 (32 GiB VRAM)** into **`678.26 GiB`** (`65` shards) with near-lossless fidelity against BF16 Gold.

- **Serving Recipe & Full Reproducible Pipeline:** [BobClawblaw/ergo-exl3-2x-m5-ultra](https://github.com/BobClawblaw/ergo-exl3-2x-m5-ultra)
- **Full Technical Report & L00-L63 Telemetry:** [`QUANTIZATION.md`](QUANTIZATION.md) | [`eval_report.json`](eval_report.json) | [`SHA256SUMS`](SHA256SUMS)
- **Recommended Speculative Drafter:** [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)

---

## 1. Held-Out Quality Gate vs. `Amazon-FMR/Ergo-bf16` Gold

Evaluated in exact **FP64** over the full **262,144-token vocabulary** on **65,472 strictly disjoint held-out next-token predictions** (`64 × 1,024` sequences across Code, Technical, Wiki, and C4, separated from all calibration text by a 10 KB gap):

| Metric | Official Amazon MXFP4 (`Amazon-FMR/Ergo`) | TFQ 3.00 bpw | **Ergo-EXL3-5.0bpw (Ours)** | Margin vs. Official MXFP4 |
|---|---:|---:|---:|---|
| **Disk / Memory Footprint** | `583.1 GiB` | `426.4 GiB` | **`678.26 GiB`** | Fits 2× 512 GB M5 Ultra (~339 GiB/Mac) |
| **Overall Forward KL** | `0.0270` | `0.0304` | **`0.00530`** | **5.09× lower KL** |
| **Overall Reverse KL** | - | - | **`0.00528`** | Symmetric / near-lossless |
| **Top-1 Token Agreement** | `95.87%` | `95.89%` | **`97.25%`** | **+1.38 pp** (33.4% fewer Top-1 flips) |
| **Top-5 Token Agreement** | - | - | **`99.992%`** | Virtually lossless |
| **Perplexity (BF16 Gold -> Quant)** | - | - | **`5.5434 -> 5.5445`** | **`+0.019%` delta PPL** |

| Domain (`16,368` tokens each) | Forward KL | Reverse KL | Top-1 Agreement | Top-5 Agreement | PPL Gold → Quant (`ΔPPL`) |
|---|---:|---:|---:|---:|---|
| **Code** | `0.00326` | `0.00316` | **`98.72%`** | `99.994%` | `1.8053 → 1.8074` (`+0.113%`) |
| **Technical** | `0.00471` | `0.00470` | `97.09%` | `99.994%` | `9.5637 → 9.5588` (`-0.052%`) |
| **Wiki** | `0.00568` | `0.00569` | `97.26%` | **`100.000%`** | `4.7508 → 4.7473` (`-0.075%`) |
| **C4** | `0.00755` | `0.00758` | `95.93%` | `99.982%` | `11.5126 → 11.5227` (`+0.088%`) |

---

## 2. How It Was Converted from Raw `2.06 TiB` BF16 on a Single RTX 5090

Quantizing a **1.1-trillion-parameter (`2.06 TiB`) BF16** model on a single consumer **RTX 5090 (32 GiB VRAM, 123 GiB DDR5 host RAM)** was achieved through a streaming, layer-by-layer architecture documented in full in [`QUANTIZATION.md`](QUANTIZATION.md):

### Streaming Memory & Storage Architecture
- **One Layer per Shard:** `Amazon-FMR/Ergo-bf16` stores exactly one transformer layer per safetensors shard (`model-00003`..`model-00065`, `~34.6 GiB` each), with embeddings + final norm + LM head in `model-00001` (`12.0 GiB`) and dense `L00` in `model-00002` (`1.28 GiB`).
- **Peak Resource Envelope:** Only one BF16 layer shard (`~34.6 GiB`) is loaded in CPU RAM at a time and only one expert (`[8192, 4096]` + `[4096, 8192]` + `[8192, 8192]` Hessian) is quantized on the GPU at a time, holding steady-state **VRAM under 8 GiB** and **host RAM under 65 GiB**.
- **Atomic Per-Layer Resume & Prefetching:** After each layer, `cal_res.pt` (`16 GiB`), `eval_res_bf16.pt` (`2 GiB`), `eval_res_q.pt` (`2 GiB`), and `progress.json` are committed atomically via `os.replace`, and the consumed input BF16 shard is evicted to keep rolling disk cache compact. A plain-HTTPS resumable prefetcher (`prefetch_shards.sh`) kept 2-5 shards queued ahead of the GPU after `hf-xet` CDN throttling appeared at ~1.5 TB.
- **Compute Cost:** `40,441.3 s` (**`11.23 hours`** pure RTX 5090 compute across `32,256` matrices, `~2.50 s/expert`, median `636.6 s/layer` at `~474 W`) + `8m 14s` exact 262k-vocab FP64 KL evaluation + `10m 04s` SHA-256 verification.

### Precision Boundary (`678.26 GiB`, 65 shards)
- **Quantized to EXL3 `mul1` 5.0 bpw (`1,082.3B` params, `32,256` matrices):**
  - Routed MoE experts in layers `L01-L63` (`256` experts/layer x `feed_forward.up_proj` `[8192, 4096]` and `feed_forward.down_proj` `[4096, 8192]`), stored per expert as `<prefix>.{e}.{trellis,suh,svh,mul1}` (`trellis` `int16 [K/16, N/16, 80]`, `suh`/`svh` `float16`, `mul1` `int32` marker).
- **Kept 100% Untouched in Native BF16 / FP32 (`47.5 GiB`):**
  - `tok_embeddings.weight` (`FP32`), `output.weight` (`BF16`), `norm.weight` (`FP32`), all `64` attention blocks (`wqkv`, `wo`, `q_norm`, `k_norm`), dense `L00` MLP (`up`, `down`), all `63` shared experts (`shared_up_proj`, `shared_down_proj`, `shared_expert_output_norm`), all `63` routers (`gate_kernel`, `router_bias`), all `63 × 256` per-expert output RMSNorm scales, and all `128` post-branch norms + spherical residual scales.

### Two-Stage Affinity-Weighted & Post-Quantization MoE Hessians
Calibration uses **524,288 tokens** (`256 × 2,048`) across 5 domains (`code`, `technical`, `wiki`, `c4`, `multilingual`) plus Ergo `<ctrl0>..<ctrl100>` reasoning and tool-call turns, propagated using exact Ergo reference rounding (FP32 residual stream, `rms_norm_eps = 1e-12`, spherical residual, 3:1 local 512-window RoPE / global NoPE, sigmoid+bias top-8 routing with $2\sqrt{2}$ scaling, $\text{ReLU}^2$, and per-expert + shared output RMSNorm):

1. **Stage 1 (`up_proj[e]` `[8192, 4096]`):** Forms an affinity-weighted Hessian over tokens routed to expert $e$, regularized by the layer-wide pre-FFN second moment $H_{\text{shared}}$ with $\epsilon = 0.01$:
   $$H_{\text{up}}^{(e)} = \sum_{t \in T_e} w_{t,e}\, x_t^\top x_t + \epsilon \left(\sum_{t \in T_e} w_{t,e}\right) H_{\text{shared}}$$
   Quantized via `exllamav3` (`quantize_exl3`: Hadamard rotation + LDLQ + 65,536-state trellis Viterbi, `K = 5`, `mul1 = True`, `apply_out_scales = True`, `sigma_reg = 0.025`, `scale_refit = True`), returning both packed tensors and exact dequantized $W_{\text{up},q}^{(e)}$.
2. **Stage 2 (`down_proj[e]` `[4096, 8192]`, Post-Quantization Hessian):** Passes expert $e$'s routed tokens through the **already-quantized** $W_{\text{up},q}^{(e)}$:
   $$h_{t,q} = \text{BF16}\!\left(\text{ReLU}(x_t W_{\text{up},q}^{(e)})^2\right), \qquad H_{\text{dn}}^{(e)} = \sum_{t \in T_e} w_{t,e}\, h_{t,q}^\top h_{t,q} + \epsilon \left(\sum_{t \in T_e} w_{t,e}\right) H_{\text{bg}}^{(e)}$$
   with a 4,096-row uniform background Hessian $H_{\text{bg}}^{(e)}$ to keep rare $\text{ReLU}^2$ channels well-conditioned. Conditioning `down_proj` on quantized $\text{ReLU}^2$ activations compensates for `up_proj`'s quantization error and achieves **3.4× lower median Hessian proxy error** (`2.54e-5` vs. `8.52e-5`).

---

## 3. Key Scientific Findings (Documented Across All 64 Layers)

By advancing **three parallel residual tracks** (`cal_res`, `eval_res_q`, and untouched `eval_res_bf16`) in a single streaming pass over `2.06 TiB`, we measured exact layer-by-layer drift without needing a second pass over the raw BF16 weights:

1. **Stage-2 Conditioning + $\text{ReLU}^2$ Sparsity:** Across all `63` MoE layers (`32,256` matrices), `down_proj` median layer-mean Hessian proxy error (`2.54e-5`, max `5.59e-5`) is **3.4× smaller** than `up_proj` (`8.52e-5`, max `1.26e-4`).
2. **Spherical-Residual Plateau + Final-Layer Manifold Contraction:** Mid-stack hidden-state relative L2 distance rises from `0.27%` (`L01`) to `31.73%` (`L24`) from borderline top-8-of-256 expert routing swaps, plateaus across 33 consecutive layers (`L28-L60`, peaking at `42.72%` at `L59`) under Ergo's norm-bounded spherical residual, and then **contracts by 5x across the final three layers**:
   $$\text{L60: } 41.92\% \;\longrightarrow\; \text{L61: } 33.04\% \;\longrightarrow\; \text{L62: } 12.77\% \;\longrightarrow\; \text{L63: } \mathbf{8.55\%}$$
   At `L63`, `8.55%` relative L2 corresponds to **~`99.63%` cosine similarity** with BF16 Gold, demonstrating why mid-stack hidden-state L2 distance alone is a misleading proxy for MoE quantization fidelity.

---

## 4. Verification & Serving

### Checkpoint Integrity
- **`tensorfold exl3 inspect`:** `32,256 / 32,256` EXL3 groups valid (`bad: 0`), `mul1=32256`, `suh/svh=32256`, `5.0bpw=32256`.
- **Checksums:** All 65 shards (`130,047` tensors) verified in [`SHA256SUMS`](SHA256SUMS).

### Serving on 2× 512 GB Apple M5 Ultra (Thunderbolt 5 RDMA)
Use the complete open-source serving recipe and native Metal 4 engine at **[BobClawblaw/ergo-exl3-2x-m5-ultra](https://github.com/BobClawblaw/ergo-exl3-2x-m5-ultra)** (`tensorfold` commit `3f6c93580`):
- Hybrid **TP=2 + EP=2** over Thunderbolt 5 RDMA (`~357 GiB` wired/Mac, up to 1M context) with Block-128 scaled INT16 RDMA partials (`49.2%` wire reduction, 15-bit precision), fused `ergo_exl3_combine` + `ergo_router`, flattened `SK=4` EXL3 prefill tiles, and 0-ULP `bf16_linear_hi` (`9..12` rows).
- Rank-0-only unsharded Q4/64 [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) speculative drafter (`3.00 GiB` Rank 0, `0 GiB` Rank 1) with Markov top-3 depth-3 sibling tree drafting, 0-ULP logical-order tree attention, in-place KV compaction, batched 2-stream shared verification (`hidden_rows = true`), and synchronized 2-Mac prompt-cache KV snapshots.
- Verified lossless throughput on 2× 512 GB M5 Ultra ([`20261206-065035-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261206-065035-logic/)):
  - **Cold Prefill:** **`645.5 tok/s`** (2.4K), **`671.2 tok/s`** (8K), **`639.7 tok/s`** (16K), **`565.8 tok/s`** (47K)
  - **Single-Stream Speculative Decode (`4/4 EXACT` greedy parity):** **`22.2-23.8 tok/s`** avg (`26.1-28.7` structured, `23.2-24.8` code, `22.0-24.5` list, `17.6-19.2` prose)
  - **2-Stream Concurrent Decode (`hidden_rows = true`):** **`28.3-30.5 agg tok/s`** wall (`31.8-33.0` overlap sum), bit-exact vs single-stream SHAs
  - **Qualification Gates:** **`10/10` (100%)** 10-question logic-thinking at **`15.7 tok/s`** (`0` `<think>` leaks), **`18/18`** structured (`drafted == plain 12/12`), **`5/5`** tool calling.
