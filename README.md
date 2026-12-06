(Yo. Still actively working on this stuff. Just publishing "for science" as I work to improve shit. 
I do not recommend devoting any time or resources to this, yet - Dec 5.8:19pm CST)

# Amazon Ergo (1.1T / 55B Active) — 2× 512 GB Apple M5 Ultra TB5 RDMA Recipe

Serve official **Amazon Ergo** (`ErgoForCausalLM`, 1.1T total / 55B active, 64 layers, 256 routed experts + shared expert, 1M context) across **two 512 GB Apple M5 Ultra Mac Studios** connected via **Thunderbolt 5 RDMA (`MCDMA`)** using TensorFold's native Metal engine (`zig/src/families/ergo/`).

- **EXL3 5.0 bpw Weights (Hugging Face):** **[`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)** (`678.26 GiB`, 65 shards, KL `0.00530` vs. BF16 gold)
- **Speculative Drafter (Hugging Face):** **[`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)** (`6.48 GB` BF16)
- **Source BF16 Weights:** [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (`2.06 TiB`)
- **Quantization Writeup & L00–L63 Telemetry:** [`QUANTIZATION.md`](QUANTIZATION.md) · [`MODEL_CARD.md`](MODEL_CARD.md)

## Highlights

- **Hybrid TP=2 + EP=2 over Thunderbolt 5 RDMA (`rdma_en3`) on Native Metal 4:**
  - Runs on native **`MTL4CommandQueue`** (`device.queue4()`) with **2 async pipelined RDMA exchanges per layer** (post-attention + fused post-MoE/shared) using `posted`/`landed` `MTLSharedEvent` seams across the 64-slot queue ring and atomic-coherent peer reads.
  - Attention (`64Q / 8KV`, 48 local 512-window RoPE layers + 16 global NoPE layers), dense L0 MLP, shared experts, LM head, and `Ergo-dspark` drafter are **TP=2 sharded** across both M5 Ultras.
  - All 256 routed MoE experts across layers `1..63` are **EP=2 sharded** (`[0..128)` on Rank 0, `[128..256)` on Rank 1).
  - **Custom Apple M5 Ultra Metal 4 Kernels:**
    - Double-buffered `uint4` TG-SRAM `SK=8` EXL3 `mul1` 5.0 bpw kernels (`fast10_m4`, `fast10_m8`, `M_TILE=32` `fast10_prefill`) achieving **869 GB/s** cold DRAM bandwidth.
    - Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) **`128×128` BF16 prefill GEMM** and **tiled `Br=32/Bc=32` FlashAttention-2 prefill** (`attn_prefill.metal`) with **1,024-token prefill chunks**.
    - Adaptive 128-bit `2×bfloat4` BF16 decode linear (`937 GB/s` on `rows=1`, `916 GB/s` on `rows=5`), overlapped routed+shared MoE dispatch, and vectorized DSpark kernels.
- **Dual Quantization Support:**
  - **EXL3 `mul1` 5.0 bpw (Primary — [`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)):** Hessian-calibrated directly from [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (~678 GiB total, ~339 GiB/Mac), with all attention, L0 dense MLP, shared experts, routers, embeddings, LM head, and norms kept in untouched native BF16/FP32.
  - **Native MXFP4 (Fallback):** Runs official [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) and `OpenUncensored/Ergo-Uncensored` checkpoints directly (~583 GiB total, ~292 GiB/Mac).
- **Full OpenAI Serving Capabilities & Speculative Drafting ([`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)):**
  - TP=2 sharded 5-layer Qwen3 sliding-window drafter (`block_size = 8`, `sample_from_anchor = true`, 5 residual taps `[1, 16, 31, 46, 61]`, rank-256 Markov head, 6.48 GB BF16) with lossless target verification.
  - Full 2-Mac sampling (`temperature`, `top_p`, `top_k`, `min_p`, bit-exact `seed`), repetition/frequency/presence penalties, **`xgrammar` structured JSON schema & `tool_choice: "required"`**, native `<ctrl1>`/`<ctrl2>` reasoning & `<ctrl3>`/`<ctrl4>` tool-call parsing, and 2-Mac synchronized KV + DSpark prefix caching (`48` local ring + `16` global layers + `5` DSpark sliding rings).

## Hardware Requirements

- **2× Apple M5 Ultra Mac Studio (512 GB unified memory each)** connected via Thunderbolt 5 cable (`rdma_en3`, e.g. `192.0.2.1` ↔ `192.0.2.2`).
- **macOS wired GPU memory limit** raised to at least `471040` MiB (460 GiB; `491520` / 480 GiB tested) on both Macs:
  ```bash
  sudo sysctl iogpu.wired_limit_mb=491520
  ```
- **MCDMA** built on both Macs (`~/github/MCDMA/build/rpc/libmcdma-fabric.dylib`).
- **~700 GiB free NVMe** on each Mac for the EXL3 5.0 bpw checkpoint + `Ergo-dspark`.

## Quick Start

1. Copy `local.example.toml` to `local.toml` and set your local paths and peer SSH host:
   ```bash
   cp local.example.toml local.toml
   ```
2. Validate configuration and inspect generated rank commands:
   ```bash
   python3 -m mac validate
   ```
3. Build `tensorfold-native` and sync to Rank 1:
   ```bash
   python3 -m mac build
   ```
4. Download weights and sync to Rank 1 over Thunderbolt 5:
   ```bash
   python3 -m mac download
   ```
5. Start the 2-Mac cluster and test chat:
   ```bash
   python3 -m mac up
   python3 -m mac status
   python3 -m mac chat "Explain how hybrid TP=2 + EP=2 splits an MoE layer."
   python3 -m mac down
   ```

## Profiles & Environment Overrides

- `serve.profile = "chat"` (default): enables `Amazon-FMR/Ergo-dspark` speculative drafting.
- `serve.profile = "reference"` or `DRAFTS=0`: disables drafting (`--no-drafts`) for lossless parity reference runs.
- `THINKING=0`: disables Ergo reasoning (`--no-thinking`).
- `CONTEXT=262144`: adjust maximum context (up to `1048576`; only the 16 global layers scale linearly with context).

## Verification & Qualification

Run recipe unit tests:
```bash
python3 -m unittest discover -s tests -v
```

### EXL3 `mul1` 5.0 bpw Quality Gate (Completed)

Exact 262,144-vocab FP64 held-out evaluation against `Amazon-FMR/Ergo-bf16` Gold (`65,472` strictly disjoint tokens — see [`QUANTIZATION.md`](QUANTIZATION.md) and [`evidence/eval_report.json`](evidence/eval_report.json)):

- **Overall KL:** `0.00530` (**5.09× lower** than official Amazon MXFP4 `0.0270`), Reverse KL `0.00528`
- **Top-1 / Top-5 Agreement:** `97.25%` (`98.72%` on Code) / `99.992%` (`100.000%` on Wiki)
- **Perplexity:** `5.5445` vs. BF16 Gold `5.5434` (`+0.019%` ΔPPL)
- **Quantization scripts & full `L00–L63` telemetry:** archived under [`quant/`](quant/) (supports both `--backend cuda` and Apple Silicon `--backend metal` via TensorFold's `libtf_exl3_quant.dylib`) and [`evidence/quant_5090/`](evidence/quant_5090/)

### Live 2× M5 Ultra Metal 4 Performance Snapshot

Measured on two 512 GB Apple M5 Ultra Mac Studios over TB5 RDMA (`356.5 GiB` wired per Mac, `context = 131072`, `parallel = 2`, EXL3 5.0 bpw + `Ergo-dspark`; raw snapshot in [`evidence/metal4_showcase_bench.json`](evidence/metal4_showcase_bench.json)):

| Workload | Measured Throughput | Notes |
|---|---|---|
| **Cold Prefill (2.8K / 5.8K / 14.8K)** | **`475.1 / 484.0 / 475.2 tok/s`** | Flat throughput up to 15K context (`prompt_rows = 1024`, Metal 4 NA GEMM + tiled FlashAttention) |
| **Warm Multi-Turn Prompt Cache (2.4K)** | **`0.283 s` TTFT** (`18.4×` vs `5.197 s` cold) | `2373 / 2395` tokens restored across 64 KV + 5 DSpark rings |
| **Structured JSON (`xgrammar`)** | **`35.18 tok/s`** | Valid JSON schema + `tool_choice: "required"` verified |
| **Greedy Coding Decode (`btrees_128` / `code_256`)** | **`23.22 / 20.58 tok/s`** | Lossless `Ergo-dspark` verification (calibrated 1–8 row windows: `70.2..114.7 ms`) |
| **Reasoning Decode (`thinking_256`)** | **`19.68 tok/s`** | `45.8%` DSpark acceptance (`162/354`) across `<ctrl1>..<ctrl2>` chain of thought |
| **Concurrent 2-Stream Batching** | **`17.66 tok/s` aggregate** | `2 × 128` tokens in `14.50 s` |

Full official `recipe_harness` serving qualification results (decode ruler, long-context prefill, concurrency, and soak) will be recorded under `evidence/`.
