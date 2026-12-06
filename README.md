(Yo. Still actively working on this stuff. Just publishing "for science" as I work to improve shit. 
I do not recommend devoting any time or resources to this, yet - Dec 5.8:19pm CST)

# Amazon Ergo (1.1T / 55B Active) — 2× 512 GB Apple M5 Ultra TB5 RDMA Recipe

Serve official **Amazon Ergo** (`ErgoForCausalLM`, 1.1T total / 55B active, 64 layers, 256 routed experts + shared expert, 1M context) across **two 512 GB Apple M5 Ultra Mac Studios** connected via **Thunderbolt 5 RDMA (`MCDMA`)** using TensorFold's native Metal engine (`zig/src/families/ergo/`).

- **EXL3 5.0 bpw Weights (Hugging Face):** **[`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)** (`678.26 GiB`, 65 shards, KL `0.00530` vs. BF16 gold)
- **Speculative Drafter (Hugging Face):** **[`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)** (`6.48 GB` BF16)
- **Source BF16 Weights:** [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (`2.06 TiB`)
- **Quantization Writeup & L00–L63 Telemetry:** [`QUANTIZATION.md`](QUANTIZATION.md) · [`MODEL_CARD.md`](MODEL_CARD.md)

## Highlights

- **Hybrid TP=2 + EP=2 over Thunderbolt 5 RDMA (`rdma_en3`):**
  - Attention (`64Q / 8KV`, 48 local 512-window RoPE layers + 16 global NoPE layers), dense L0 MLP, shared experts, LM head, and `Ergo-dspark` drafter are **TP=2 sharded** across both M5 Ultras.
  - All 256 routed MoE experts across layers `1..63` are **EP=2 sharded** (`[0..128)` on Rank 0, `[128..256)` on Rank 1).
  - **2 RDMA exchanges per layer** (post-attention + post-MoE/shared fused into a single exchange) synchronized via time-bounded spin-wait (`Pair.beginExchange` / `Pair.spinWait`) with unified Metal 4 `SK=8` BF16 and EXL3 `fast10` kernels on Apple M5 Ultra (G17).
- **Dual Quantization Support:**
  - **EXL3 `mul1` 5.0 bpw (Primary — [`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)):** Hessian-calibrated directly from [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (~678 GiB total, ~339 GiB/Mac), with all attention, L0 dense MLP, shared experts, routers, embeddings, LM head, and norms kept in untouched native BF16/FP32.
  - **Native MXFP4 (Fallback):** Runs official [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) and `OpenUncensored/Ergo-Uncensored` checkpoints directly (~583 GiB total, ~292 GiB/Mac).
- **Native Speculative Drafting ([`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)):**
  - TP=2 sharded 5-layer Qwen3 sliding-window drafter (`block_size = 8`, 5 residual taps `[1, 16, 31, 46, 61]`, rank-256 Markov head, 6.48 GB BF16), lossless greedy verification against the target model.
- **Ergo Native Control Tokens & Prompt Caching:**
  - Maps Ergo's native `<ctrl1>`/`<ctrl2>` reasoning markers and `<ctrl3>`/`<ctrl4>` tool-call blocks cleanly to OpenAI `reasoning_content` and `tool_calls`.
  - Bounded Metal residency sets and 2-Mac synchronized KV prefix snapshots (`48` local ring + `16` global layers + `5` DSpark drafter sliding rings).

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

Full `recipe_harness` serving qualification results (decode ruler, long-context prefill, concurrency, and soak) will be recorded under `evidence/`.
