# Amazon Ergo (1.1T / 55B Active) — 2× 512 GB Apple M5 Ultra TB5 RDMA Recipe (EXL3 5.0 bpw)

> **Project Status — Completed Research Reference (Retired for Daily Use):**
> This 5.0 bpw EXL3 recipe is **complete and published for science**, including full lossless Metal 4 / TB5 RDMA / Markov-tree speculative-decoding optimization (`3f6c93580`), L00–L63 quantization telemetry, and qualification evidence (`10/10` logic-thinking, `4/4 EXACT` speculative parity, `18/18` structured, `5/5` tools, `671 tok/s` cold prefill, `22–29 tok/s` single-stream decode, `28–33 agg tok/s` 2-stream).
>
> **We have abandoned the 5.0 bpw checkpoint for daily use.** After exhausting all lossless kernel, RDMA, batching, and drafting optimizations, 5.0 bpw routed experts + untouched BF16 non-MoE weights (`678 GiB` total) saturate the physical memory-bandwidth and TB5 handoff ceiling of 2× M5 Ultra (~90–105 ms/round). Future daily-use work is moving to a faster, smaller quantization (e.g. lower-bit EXL3 routed experts + quantized dense weights) built with our native Metal EXL3 quantizer engine.

Serve official **Amazon Ergo** (`ErgoForCausalLM`, 1.1T total / 55B active, 64 layers, 256 routed experts + shared expert, 1M context) across **two 512 GB Apple M5 Ultra Mac Studios** connected via **Thunderbolt 5 RDMA (`MCDMA`)** using TensorFold's native Metal engine (`zig/src/families/ergo/`).

- **EXL3 5.0 bpw Weights (Hugging Face):** **[`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)** (`678.26 GiB`, 65 shards, KL `0.00530` vs. BF16 gold)
- **Speculative Drafter (Hugging Face):** **[`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)** (`6.48 GB` BF16)
- **Source BF16 Weights:** [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (`2.06 TiB`)
- **Quantization Writeup & L00–L63 Telemetry:** [`QUANTIZATION.md`](QUANTIZATION.md) · [`MODEL_CARD.md`](MODEL_CARD.md)

## Highlights

- **Hybrid TP=2 + EP=2 over Thunderbolt 5 RDMA (`rdma_en3`) on Native Metal 4:**
  - Runs on native **`MTL4CommandQueue`** (`device.queue4()`) with **2 async pipelined Block-128 scaled INT16 RDMA exchanges per layer** (post-attention + fused post-MoE/shared; 49.2% wire reduction at 15-bit precision with rank-symmetric dequantization) using bare intermediate `commitBare()` submits, `posted`/`landed` `MTLSharedEvent` seams across the 64-slot queue ring, and atomic-coherent peer reads.
  - Attention (`64Q / 8KV`, 48 local 512-window RoPE layers + 16 global NoPE layers), dense L0 MLP, shared experts, and LM head are **TP=2 sharded** across both M5 Ultras.
  - All 256 routed MoE experts across layers `1..63` are **EP=2 sharded** (`[0..128)` on Rank 0, `[128..256)` on Rank 1).
  - **Custom Apple M5 Ultra Metal 4 Kernels:**
    - Double-buffered `uint4` TG-SRAM EXL3 `mul1` 5.0 bpw kernels (`fast10_m8`, `fast10_m16`, flattened `SK=4` `M_TILE=32` `fast10_prefill`) plus fused `ergo_exl3_combine` (rotate_out + per-expert RMSNorm + weighted sum + Block-128 INT16 pack) and fused `ergo_router` local-EP ID emission.
    - Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) **`128×128` BF16 prefill GEMM** and **tiled `Br=32/Bc=32` FlashAttention-2 prefill** (`attn_prefill.metal`) with **1,024-token prefill chunks**.
    - 0-ULP bit-exact BF16 decode linear paths up to 12 rows (`bf16_linear` 1–7, `bf16_linear_2c` 8, single-pass `bf16_linear_hi` 9–12), overlapped routed+shared MoE dispatch, and batched multi-stream shared forward verification (`hidden_rows = true`, `batch_rows = 12`).
- **Dual Quantization Support:**
  - **EXL3 `mul1` 5.0 bpw (Primary — [`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)):** Hessian-calibrated directly from [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (~678 GiB total, ~339 GiB/Mac), with all attention, L0 dense MLP, shared experts, routers, embeddings, LM head, and norms kept in untouched native BF16/FP32.
  - **Native MXFP4 (Fallback):** Runs official [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) and `OpenUncensored/Ergo-Uncensored` checkpoints directly (~583 GiB total, ~292 GiB/Mac).
- **Full OpenAI Serving Capabilities & Markov Tree Speculative Drafting ([`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)):**
  - Rank-0-only unsharded 4-bit/64 affine 5-layer Qwen3 sliding-window drafter (`3.00 GiB` on Rank 0, `0 GiB` on Rank 1, `block_size = 8`, `sample_from_anchor = true`, 5 residual taps `[1, 16, 31, 46, 61]`, coalesced rank-256 Markov head with exact step-0 top-3 LSE probabilities + depth-3 sibling continuations, draft-only Q4/64 `lm_head`, async `absorb()`, and built-in `confidence_head` wired into `lanes` `draft_probabilities`) running in one single zero-RDMA command buffer (`5.8–6.1 ms` for 7 drafts + siblings, batched across concurrent streams) with 0-ULP logical-order tree attention (`ergo_flash_attn`) and in-place KV compaction (`ergo_kv_compact`).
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

### Live 2× M5 Ultra Metal 4 Performance Snapshot (`3f6c93580`)

Measured on two 512 GB Apple M5 Ultra Mac Studios over TB5 RDMA (`356.9 GiB` wired per Mac, `context = 131072`, `parallel = 2`, EXL3 5.0 bpw + `Ergo-dspark`, `caffeinate -d -i -u` active on both Macs):

| Workload | Measured Throughput | Notes |
|---|---|---|
| **Cold Prefill (2.4K / 8K / 16K)** | **`645.5 / 671.2 / 639.7 tok/s`** | **+37% to +40%** over `463–480 tok/s` baseline (Block-128 INT16 RDMA + fused `exl3_combine` + flattened `SK=4` EXL3 tiles) |
| **Long-Context Cold Prefill (20K / 47K)** | **`629.7 / 565.8 tok/s`** | `20,166` tok in `32.03s`, `46,667` tok in `82.48s` |
| **Warm Multi-Turn Prompt Cache (2.4K)** | **`0.283 s` TTFT** | Restored across 64 KV + 5 DSpark rings |
| **Single-Stream Speculative Decode (4 domains)** | **`22.2–23.8 tok/s` avg** (`26.1–28.7` structured, `23.2–24.8` code) | Lossless `Ergo-dspark` Markov tree drafting (**4/4 EXACT** greedy parity; calibrated 1–12 row windows: `70.4..132.3 ms`) |
| **Concurrent 2-Stream Shared Batching (`hidden_rows=true`)** | **`28.3–30.5 agg tok/s` wall** (`31.8–33.0` overlap sum) | **+70% to +84%** over `16.6 agg tok/s` baseline (`prose+code` / `code+structured`, bit-exact parity vs single-stream SHAs) |
| **10-Question Logic Gate (`workers=2`, Thinking On)** | **`15.7 tok/s` (`10/10`, 100.0%)** | **+84.7%** over `8.5 tok/s` baseline (`29.2 tok/s` peak on `dedup-invariant`, `0` truncated, `0` `<think>` leaks) |

## Official `recipe-harness` Qualification (`20261206-065035-logic`)

### Engineering Progression (`4984a6cd5` → `3f6c93580`)

| Run | Engine Commit | Speculative Parity | Speculative (Drafted / Plain) | Logic (Thinking On, `workers=2`) | Cold Prefill (8K) | Structured / Tools | Key Changes |
|---|---|---|---|---|---|---|---|
| [`20261205-204039-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261205-204039-logic/) | `4984a6cd5` | `1/4` DIFF | `21.4 / 10.5 tok/s` (`2.04x`) | `10/10` (`7.7 tok/s`, `0` leaks) | `~475 tok/s` | `18/18` / `5/5` | Initial Metal 4 + DSpark baseline |
| [`20261205-232640-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261205-232640-logic/) | `44a6fb403` | **`4/4` EXACT** | `19.6 / 10.2 tok/s` (`1.92x`) | `10/10` (`7.7 tok/s`, `0` leaks) | `~480 tok/s` | `18/18` / `5/5` | Fixed `ergo_tg_sum32` barrier race; unified cold/cached prefill parity; `O(V)` top-1024 nucleus sampler (`19.6 -> 0.32 ms/row`), `exl3_fast10_m16`, 2-stream DSpark absorb-before-draft fix, zero-race Rank 1 keepalive |
| [`20261206-022208-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261206-022208-logic/) | `f870e3fbc` | **`4/4` EXACT** | `21.2 / 10.0 tok/s` (`2.12x`) | `10/10` (`8.5 tok/s`) | `479.9 tok/s` | `18/18` / `5/5` | Bare Metal 4 intermediate RDMA commits (`commitBare()`); Rank-0-only unsharded Q4/64 affine DSpark (`3.00 GiB` Rank 0, `0 GiB` Rank 1, `5.6 ms` single-CB zero-RDMA `propose`); wired DSpark `confidence_head` into `lanes` `draft_probabilities` |
| [`20261206-065035-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261206-065035-logic/) | `3f6c93580` | **`4/4` EXACT** | **`22.2 / 10.2 tok/s` (`2.18x`)** | **`10/10` (`15.7 tok/s`, `0` leaks)** | **`671.2 tok/s` (+39.9%)** | **`18/18` / `5/5`** | Block-128 scaled INT16 RDMA partials (`49.2%` wire cut, 15-bit precision); fused `ergo_exl3_combine` + `ergo_router`; flattened `SK=4` EXL3 prefill tiles; 0-ULP `bf16_linear_hi` (`9..12` rows); batched Rank-0 DSpark (`proposeBatch`) + true 2-stream shared forward batching (`hidden_rows=true`, `batch_rows=12`, `+84.7%` on `logic-thinking`); Markov top-3 depth-3 sibling tree drafting with 0-ULP logical-order `ergo_flash_attn` & `ergo_kv_compact` |

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/) | [Run `20261206-065035-logic` Dossier](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261206-065035-logic/)

- **Thinking Off** (`max_tokens=4,096`): **6/10 (60.0%)** | **17.0 tok/s** | 2,214 completion tokens | 130.3s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **15.7 tok/s** | 6,053 completion tokens | 15,935 reasoning chars | 385.3s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **FAIL** (`5`, 14.1 tok/s, 20.78s, 293 tok) | **PASS** (`3`, 15.1 tok/s, 72.49s, 1,098 tok, 4,228c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 13.6 tok/s, 12.06s, 164 tok) | **PASS** (`C`, 15.2 tok/s, 18.89s, 288 tok, 960c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **FAIL** (`Alice`, 12.6 tok/s, 3.16s, 40 tok) | **PASS** (`Bob`, 15.5 tok/s, 40.45s, 627 tok, 1,969c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 14.7 tok/s, 34.82s, 511 tok) | **PASS** (`Delta`, 14.3 tok/s, 32.98s, 471 tok, 1,182c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 19.4 tok/s, 14.15s, 274 tok) | **PASS** (`25`, 15.4 tok/s, 15.73s, 242 tok, 448c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **FAIL** (`21`, 8.6 tok/s, 1.86s, 16 tok) | **PASS** (`23`, 16.6 tok/s, 33.96s, 565 tok, 1,203c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 16.2 tok/s, 15.41s, 249 tok) | **PASS** (`68`, 16.0 tok/s, 44.68s, 714 tok, 1,350c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`17`, 5.4 tok/s, 1.12s, 6 tok) | **PASS** (`21`, 13.7 tok/s, 66.80s, 912 tok, 2,868c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 26.5 tok/s, 22.85s, 606 tok) | **PASS** (`58`, 17.5 tok/s, 50.89s, 891 tok, 1,346c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 13.4 tok/s, 4.12s, 55 tok) | **PASS** (`100`, 29.2 tok/s, 8.39s, 245 tok, 381c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **22.2 tok/s** vs Undrafted **10.2 tok/s** (**2.18x** speedup) | Greedy parity **4/4** exact

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 17.6 | 10.2 | **1.73x** | 0.37s | **EXACT** (`d544042f16b9`) |
| `code` | 23.2 | 10.2 | **2.27x** | 0.30s | **EXACT** (`e0d1ed0da22e`) |
| `structured` | 26.1 | 10.3 | **2.53x** | 0.31s | **EXACT** (`bf7dc5640f2c`) |
| `list` | 22.0 | 10.3 | **2.14x** | 0.32s | **EXACT** (`b1ccac604587`) |

### built-in vision check

Skipped: model advertises capabilities.vision = false (text-only)

### checks

| Check | Result |
|---|---|
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |
