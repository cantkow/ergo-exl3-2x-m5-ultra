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

# Ergo-EXL3-4.0bpw-mcg (`mcg` Codebook)

Hessian-calibrated **EXL3 (`mcg` codebook, 4.0 bpw)** quantization of raw [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (`2.06 TiB`, 1.1T total / 55B active parameters, 64 layers, 256 routed experts + shared expert, 1M context), converted on a single consumer NVIDIA GeForce RTX 5090 (32 GiB VRAM) into **`553 GiB`** (`65` shards) with **3.33x lower KL divergence** than official Amazon MXFP4.

- **2x M5 Ultra Serving Recipe (1M Context, TB5 RDMA):** [BobClawblaw/ergo-exl3-2x-m5-ultra](https://github.com/BobClawblaw/ergo-exl3-2x-m5-ultra)
- **Live `recipe-harness` Dashboards:** [Logic `20261207-205221-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261207-205221-logic/) | [Speed `20261207-210000-speed`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261207-210000-speed/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/)
- **Single-Mac Sibling (1x 512 GB M5 Ultra):** [BobClawblaw/Ergo-EXL3-2.5bpw-dense5bpw-mul1](https://huggingface.co/BobClawblaw/Ergo-EXL3-2.5bpw-dense5bpw-mul1) ([recipe](https://github.com/BobClawblaw/ergo-exl3-2p5bpw-m5-ultra))
- **Archived 5.0 bpw Reference:** [BobClawblaw/Ergo-EXL3-5.0bpw](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)
- **Recommended Speculative Drafter:** [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) (`6.48 GB` BF16)

---

## 1. Held-Out Quality Gate vs. `Amazon-FMR/Ergo-bf16` Gold

Evaluated in exact **FP64** over the full **262,144-token vocabulary** on **65,472 strictly disjoint held-out next-token predictions** (`64 x 1,024` sequences across Code, Technical, Wiki, and C4, separated from all calibration text by a 10 KB gap):

| Metric | Official Amazon MXFP4 (`Amazon-FMR/Ergo`) | **Ergo-EXL3-4.0bpw-mcg (This Model)** | Ergo-EXL3-5.0bpw (`mul1`) | Margin vs. Official MXFP4 |
|---|---:|---:|---:|---|
| **Disk Footprint** | `583.1 GiB` | **`553 GiB`** (`65` shards) | `678.26 GiB` | `30 GiB` smaller than MXFP4 |
| **Overall Forward KL** | `0.0270` | **`0.00811`** | `0.00530` | **3.33x lower KL** |
| **Overall Reverse KL** | - | **`0.00816`** | `0.00528` | Symmetric / near-lossless |
| **Top-1 Token Agreement** | `95.87%` | **`96.45%`** | `97.25%` | **+0.58 pp** fewer Top-1 flips |
| **Top-5 Token Agreement** | - | **`99.979%`** | `99.992%` | Virtually lossless |
| **Perplexity (BF16 Gold -> Quant)** | - | **`5.5434 -> 5.5549`** | `5.5434 -> 5.5445` | **`+0.206%` delta PPL** |

### Per-Domain Held-Out Breakdown (`16,368` tokens each, [`eval_report.json`](eval_report.json))

| Domain | Forward KL | Reverse KL | Top-1 Agreement | Top-5 Agreement | PPL Gold -> Quant (`delta PPL`) |
|---|---:|---:|---:|---:|---|
| **Code** | `0.00491` | `0.00500` | **`98.39%`** | **`100.000%`** | `1.8053 -> 1.8067` (`+0.075%`) |
| **Technical** | `0.00706` | `0.00705` | `96.14%` | **`100.000%`** | `9.5637 -> 9.5983` (`+0.362%`) |
| **Wiki** | `0.00991` | `0.00997` | `96.19%` | `99.963%` | `4.7508 -> 4.7652` (`+0.302%`) |
| **C4** | `0.01055` | `0.01061` | `95.09%` | `99.951%` | `11.5126 -> 11.5224` (`+0.085%`) |

---

## 2. Precision Boundary & Quantization Recipe

- **Quantized to EXL3 `mcg` 4.0 bpw (`1,082.3B` params, `32,256` matrices):**
  - Routed MoE experts in layers `L01-L63` (`256` experts/layer x `feed_forward.up_proj` `[8192, 4096]` and `feed_forward.down_proj` `[4096, 8192]`), stored per expert as `<prefix>.{e}.{trellis,suh,svh,mcg}` (`trellis` `int16 [K/16, N/16, 64]`, `suh`/`svh` `float16`, `mcg` `int32` marker).
- **Stored Untouched in Native BF16 / FP32 (`47.5 GiB`):**
  - `tok_embeddings.weight` (`FP32`), `output.weight` (`BF16`), `norm.weight` (`FP32`), all `64` attention blocks (`wqkv`, `wo`, `q_norm`, `k_norm`), dense `L00` MLP (`up`, `down`), all `63` shared experts (`shared_up_proj`, `shared_down_proj`, `shared_expert_output_norm`), all `63` routers (`gate_kernel`, `router_bias`), all `63 x 256` per-expert output RMSNorm scales, and all `128` post-branch norms + spherical residual scales.
  - At serving time on TensorFold Metal 4, `config.json` defaults `dense_quant = "q8_64"` and the 2x M5 Ultra 1M-context recipe sets `TF_ERGO_DENSE_QUANT=q4_64` (on-load Q4/64 affine quantization of non-MoE dense layers, `~338.6 GiB` wired per Mac at full `1,048,576`-token context).
- **Calibration:** Two-stage affinity-weighted MoE Hessians (`256 x 2,048` = `524,288` tokens across 5 domains plus Ergo `<ctrl0>..<ctrl100>` reasoning and tool-call turns, `affinity_eps = 0.01`, Stage-2 post-quantization `down_proj` Hessians, post-quant `scale_refit = true`). Full methodology documented in [`QUANTIZATION.md`](https://github.com/BobClawblaw/ergo-exl3-2x-m5-ultra/blob/main/QUANTIZATION.md).
- **Integrity:** All 65 shards checksummed in [`SHA256SUMS`](SHA256SUMS).

---

## 3. Verified Serving on 2x 512 GB Apple M5 Ultra (Thunderbolt 5 RDMA)

Served via **[BobClawblaw/ergo-exl3-2x-m5-ultra](https://github.com/BobClawblaw/ergo-exl3-2x-m5-ultra)** (`TensorFold` `ergo-metal-showcase` @ `437821fd2`, `TF_ERGO_DENSE_QUANT=q4_64`, `context = 1,048,576`, `parallel = 2`, `8 GiB` prompt cache, `338.6 GiB` wired/Mac, `28%` free RAM):

- **Cold Prefill (`3.7K / 5.6K / 7.4K / 23K`):** **`1,173 / 1,262 / 1,289 / 1,308 tok/s`**
- **Warm Multi-Turn Prompt Cache (`5.6K`):** **`0.32 s` TTFT** (`13.8x` faster vs `4.42 s` cold; `resumed == again: True`)
- **Single-Stream Speculative Decode (`Ergo-dspark`, `c=1`):** **`33.5-40.4 tok/s`** (`35.9` avg vs `26.2` plain, **`1.37x`**, **4/4 EXACT** greedy parity)
- **2-Stream Concurrent Decode (`c=2`):** **`40.1-43.3 agg tok/s`** (`0.23-0.41 s` TTFT)
- **Long-Context 25K Decode:** **`39.4 tok/s`**
- **Qualification Gates:** **`10/10` (100%)** 10-question logic (thinking on, `20.0 tok/s`, `0` `<think>` leaks; `9/10` thinking off at `22.6 tok/s`), **`18/18`** structured (`12/12` drafted == plain, bad regex -> `400`), **`3/5`** tools (`auto`, `required`, `named/thinking` pass).
