---
base_model: Amazon-FMR/Ergo-bf16
license: other
license_name: amazon-ergo-open-weight-license
license_link: LICENSE.md
tags:
  - exl3
  - quantized
  - moe
  - ergo
  - tensorfold
---

# Ergo-EXL3-5.0bpw (`mul1` Codebook)

Hessian-calibrated **EXL3 (`mul1` codebook, 5.0 bpw)** quantization of [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (1.1T total / 55B active parameters, 64 layers, 256 routed experts + shared expert, 1M context).

## Precision Layout (`678.26 GiB`, 65 shards)
- **Routed MoE experts (`L01–L63`, 32,256 matrices, 1,082.3B params):** EXL3 `mul1` **5.0 bpw** (`trellis` `int16`, `suh`/`svh` `fp16`, `mul1` marker), calibrated with 524,288 tokens (`256 × 2048`), affinity-weighted per-expert Hessians (`affinity_eps = 0.01`), Stage-2 post-quantization `down_proj` Hessians, and `scale_refit = true`.
- **All non-MoE tensors (`47.5 GiB`):** Left 100% untouched in native BF16/FP32 (`tok_embeddings`, `output.weight`, `norm.weight`, all 64 attention blocks, `L00` dense MLP, all 63 shared experts, routers, per-expert output RMSNorm scales, and spherical residual scales).

## Held-Out Quality vs. `Amazon-FMR/Ergo-bf16` Gold

Exact 262,144-vocab FP64 evaluation over **65,472 strictly disjoint held-out tokens** (`64 × 1,024`, separated from all calibration text by a 10 KB gap):

| Metric | Official Amazon MXFP4 | **Ergo-EXL3-5.0bpw** | Margin |
|---|---:|---:|---|
| **Overall KL Divergence** | `0.0270` | **`0.00530`** | **5.09× lower KL** |
| **Reverse KL Divergence** | — | **`0.00528`** | Near-lossless |
| **Top-1 Agreement** | `95.87%` | **`97.25%`** | **+1.38 pp** |
| **Top-5 Agreement** | — | **`99.992%`** | Virtually lossless |
| **Perplexity vs. BF16 Gold** | — | **`5.5445` vs. `5.5434` (`+0.019%`)** | Indistinguishable from BF16 |

| Domain (16,368 tokens each) | KL | Top-1 | Top-5 | PPL Gold → Quant (`ΔPPL`) |
|---|---:|---:|---:|---|
| **Code** | `0.00326` | **`98.72%`** | `99.994%` | `1.8053 → 1.8074` (`+0.113%`) |
| **Technical** | `0.00471` | `97.09%` | `99.994%` | `9.5637 → 9.5588` (`-0.052%`) |
| **Wiki** | `0.00568` | `97.26%` | **`100.000%`** | `4.7508 → 4.7473` (`-0.075%`) |
| **C4** | `0.00755` | `95.93%` | `99.982%` | `11.5126 → 11.5227` (`+0.088%`) |

Full methodology, per-layer `L00–L63` telemetry, and reproducible quantization scripts are documented in [`QUANTIZATION.md`](QUANTIZATION.md).
