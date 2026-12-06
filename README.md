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
  - Runs on native **`MTL4CommandQueue`** (`device.queue4()`) with **2 async pipelined FP32 RDMA exchanges per layer** (post-attention + fused post-MoE/shared) using bare intermediate `commitBare()` submits, `posted`/`landed` `MTLSharedEvent` seams across the 64-slot queue ring, and atomic-coherent peer reads.
  - Attention (`64Q / 8KV`, 48 local 512-window RoPE layers + 16 global NoPE layers), dense L0 MLP, shared experts, and LM head are **TP=2 sharded** across both M5 Ultras.
  - All 256 routed MoE experts across layers `1..63` are **EP=2 sharded** (`[0..128)` on Rank 0, `[128..256)` on Rank 1).
  - **Custom Apple M5 Ultra Metal 4 Kernels:**
    - Double-buffered `uint4` TG-SRAM `SK=8` EXL3 `mul1` 5.0 bpw kernels (`fast10_m8`, `fast10_m16`, `M_TILE=32` `fast10_prefill`) achieving **853–869 GB/s** cold DRAM bandwidth.
    - Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) **`128×128` BF16 prefill GEMM** and **tiled `Br=32/Bc=32` FlashAttention-2 prefill** (`attn_prefill.metal`) with **1,024-token prefill chunks**.
    - Adaptive 128-bit `2×bfloat4` BF16 decode linear (`937 GB/s` on `rows=1`, `916 GB/s` on `rows=5`), overlapped routed+shared MoE dispatch, and vectorized DSpark kernels.
- **Dual Quantization Support:**
  - **EXL3 `mul1` 5.0 bpw (Primary — [`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)):** Hessian-calibrated directly from [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (~678 GiB total, ~339 GiB/Mac), with all attention, L0 dense MLP, shared experts, routers, embeddings, LM head, and norms kept in untouched native BF16/FP32.
  - **Native MXFP4 (Fallback):** Runs official [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) and `OpenUncensored/Ergo-Uncensored` checkpoints directly (~583 GiB total, ~292 GiB/Mac).
- **Full OpenAI Serving Capabilities & Speculative Drafting ([`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)):**
  - Rank-0-only unsharded 4-bit/64 affine 5-layer Qwen3 sliding-window drafter (`3.00 GiB` on Rank 0, `0 GiB` on Rank 1, `block_size = 8`, `sample_from_anchor = true`, 5 residual taps `[1, 16, 31, 46, 61]`, coalesced rank-256 Markov head, draft-only Q4/64 `lm_head`, async `absorb()`, and built-in `confidence_head` wired into `lanes` `draft_probabilities`) running in one single zero-RDMA command buffer (`5.6 ms` for 7 drafts) with lossless target verification.
  - Full 2-Mac sampling (`temperature`, `top_p`, `top_k`, `min_p`, bit-exact `seed`), repetition/frequency/presence penalties, **`xgrammar` structured JSON schema & `tool_choice: "required"`**, native `<ctrl1>`/`<ctrl2>` reasoning & `<ctrl3>`/`<ctrl4>` tool-call parsing, and 2-Mac synchronized KV + DSpark prefix caching (`48` local ring + `16` global layers + `5` DSpark sliding rings).

## Hardware Requirements

- **2× Apple M5 Ultra Mac Studio (512 GB unified memory each)** connected via Thunderbolt 5 cable (`rdma_en3`, e.g. `192.0.2.1` ↔ `192.0.2.2`).
- **macOS wired GPU memory limit** raised to at least `471040` MiB (460 GiB; `491520` / 480 GiB tested) on both Macs:
  ```bash
  sudo sysctl iogpu.wired_limit_mb=491520
  ```
- **Keep displays awake on headless/remote Mac Studios:** once `displaysleep` activates (`UserIsActive = 0`), macOS IOGPU caps the M5 Ultra GPU to ~636 MHz (`~18 W`), cutting decode throughput by ~35–48%. Run `caffeinate -d -i -u` on both Macs during serving/benchmarks to keep full 1.6 GHz GPU clocks.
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

## Official `recipe-harness` Qualification (`20261206-022208-logic`)

### Engineering Progression (`4984a6cd5` → `f870e3fbc`)

| Run | Engine Commit | Speculative Parity | Speculative (Drafted / Plain) | Logic (Thinking On) | Structured / Tools | Key Changes |
|---|---|---|---|---|---|---|
| [`20261205-204039-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261205-204039-logic/) | `4984a6cd5` | `1/4` DIFF | `21.4 / 10.5 tok/s` (`2.04x`) | `10/10` (`7.7 tok/s`, `0` leaks) | `18/18` / `5/5` | Initial Metal 4 + DSpark baseline |
| [`20261205-232640-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261205-232640-logic/) | `44a6fb403` | **`4/4` EXACT** | `19.6 / 10.2 tok/s` (`1.92x`) | `10/10` (`7.7 tok/s`, `0` leaks) | `18/18` / `5/5` | Fixed `ergo_tg_sum32` barrier race; unified cold/cached prefill parity; added `O(V)` top-1024 nucleus sampler (`19.6 ms -> 0.32 ms/row`), `exl3_fast10_m16` (`853 GB/s`), 2-stream DSpark absorb-before-draft fix, and zero-race Rank 1 residency keepalive |
| [`20261206-022208-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261206-022208-logic/) | `f870e3fbc` | **`4/4` EXACT** | **`21.2 / 10.0 tok/s` (`2.12x`)** | **`10/10` (`8.5 tok/s`)** | **`18/18` / `5/5`** | Bare Metal 4 intermediate RDMA commits (`commitBare()`); Rank-0-only unsharded Q4/64 affine DSpark (`3.00 GiB` Rank 0, `0 GiB` Rank 1, `5.6 ms` single-CB zero-RDMA `propose`, coalesced `1,026 GB/s` Markov, async `absorb()`); wired DSpark `confidence_head` into `lanes` `draft_probabilities`; preserved exact FP32 RDMA partials across spherical residuals (`27.5 tok/s` structured, `24.3 tok/s` code, bit-exact SHAs vs `44a6fb403`) |

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/) | [Run `20261206-022208-logic` Dossier](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261206-022208-logic/)

- **Thinking Off** (`max_tokens=4,096`): **7/10 (70.0%)** | **10.2 tok/s** | 1,828 completion tokens | 178.9s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **8.5 tok/s** | 8,512 completion tokens | 17,456 reasoning chars | 1005.5s total | 0 truncated | 1 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 7.7 tok/s, 7.51s, 58 tok) | **PASS** (`3`, 6.8 tok/s, 205.97s, 1,410 tok, 5,260c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 9.6 tok/s, 18.30s, 175 tok) | **PASS** (`C`, 10.0 tok/s, 33.26s, 333 tok, 1,274c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **FAIL** (`Alice`, 5.3 tok/s, 1.90s, 10 tok) | **PASS** (`Bob`, 8.7 tok/s, 70.02s, 609 tok, 1,446c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 8.7 tok/s, 67.29s, 587 tok) | **PASS** (`Delta`, 8.2 tok/s, 329.76s, 2,697 tok, 915c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 11.7 tok/s, 21.46s, 252 tok) | **PASS** (`25`, 10.6 tok/s, 12.43s, 132 tok, 280c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 12.1 tok/s, 18.09s, 219 tok) | **PASS** (`23`, 12.0 tok/s, 42.47s, 508 tok, 1,008c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 11.6 tok/s, 20.82s, 241 tok) | **PASS** (`68`, 9.7 tok/s, 88.24s, 856 tok, 1,652c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`15`, 4.5 tok/s, 1.98s, 9 tok) | **PASS** (`21`, 7.9 tok/s, 135.15s, 1,063 tok, 3,915c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **FAIL** (`3`, 14.6 tok/s, 15.25s, 223 tok) | **PASS** (`58`, 9.6 tok/s, 75.68s, 723 tok, 1,353c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 8.7 tok/s, 6.24s, 54 tok) | **PASS** (`100`, 14.4 tok/s, 12.53s, 181 tok, 353c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **21.2 tok/s** vs Undrafted **10.0 tok/s** (**2.12x** speedup) | Greedy parity **4/4** exact

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 15.4 | 10.0 | **1.54x** | 0.47s | **EXACT** (`de439612dda4`) |
| `code` | 24.3 | 10.0 | **2.43x** | 0.66s | **EXACT** (`0e126c370b5a`) |
| `structured` | 27.5 | 10.0 | **2.75x** | 0.70s | **EXACT** (`d83e003c1ef4`) |
| `list` | 17.8 | 9.9 | **1.80x** | 0.71s | **EXACT** (`08b58e63d662`) |

### built-in vision check

Skipped: model advertises capabilities.vision = false (text-only)

### checks

| Check | Result |
|---|---|
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |
