# Amazon Ergo (1.1T / 55B Active) - 2x 512 GB Apple M5 Ultra TB5 RDMA Recipe (EXL3 4.0 bpw + Q4/64 Dense, 1M Context)

Serve official **Amazon Ergo** (`ErgoForCausalLM`, 1.1T total / 55B active, 64 layers, 256 routed experts + shared expert, **1,048,576-token context**) across **two 512 GB Apple M5 Ultra Mac Studios** connected via **Thunderbolt 5 RDMA (`MCDMA`)** using TensorFold's native Metal 4 engine (`zig/src/families/ergo/`).

- **Primary Daily-Use Checkpoint:** EXL3 `mcg` **4.0 bpw** routed experts + on-load `Q4/64` dense quantization (`TF_ERGO_DENSE_QUANT=q4_64`, `553 GiB` on disk, `338.6 GiB` wired per Mac at full **1M context** + **8 GiB prompt cache**, KL `0.00811` vs. BF16 gold, **3.33x lower** than official MXFP4; staged locally via `model_dir`)
- **Single-Mac Sibling Recipe (1x 512 GB M5 Ultra):** **[`BobClawblaw/ergo-exl3-2p5bpw-m5-ultra`](https://github.com/BobClawblaw/ergo-exl3-2p5bpw-m5-ultra)** (EXL3 2.5 bpw `mul1` routed + 5.0 bpw dense + `Q8/64` `lm_head`, HF [`BobClawblaw/Ergo-EXL3-2.5bpw-dense5bpw-mul1`](https://huggingface.co/BobClawblaw/Ergo-EXL3-2.5bpw-dense5bpw-mul1), `23.4-31.9 tok/s`, 10/10 thinking on, `2x 512K` context on one Mac)
- **Archived 5.0 bpw Research Checkpoint (Hugging Face):** **[`BobClawblaw/Ergo-EXL3-5.0bpw`](https://huggingface.co/BobClawblaw/Ergo-EXL3-5.0bpw)** (`678.26 GiB`, 65 shards, KL `0.00530` vs. BF16 gold; default `repo` for `python3 -m mac download`)
- **Speculative Drafter (Hugging Face):** **[`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)** (`6.48 GB` BF16)
- **Source BF16 Weights:** [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (`2.06 TiB`)
- **Quantization Writeup & Telemetry:** [`QUANTIZATION.md`](QUANTIZATION.md) | [`MODEL_CARD_4BPW.md`](MODEL_CARD_4BPW.md) | [`MODEL_CARD.md`](MODEL_CARD.md) (5.0 bpw) | [`evidence/eval_report_4.0bpw_mcg.json`](evidence/eval_report_4.0bpw_mcg.json)

## Highlights

- **Hybrid TP=2 + EP=2 over Thunderbolt 5 RDMA (`rdma_en3`) on Native Metal 4 (`437821fd2`):**
  - Runs on native **`MTL4CommandQueue`** (`device.queue4()`) with **A/B micro-batch ping-pong RDMA overlap** across a **4-slot RDMA ring** (`prompt_rows = 8192` split into `A + B <= 4096`), hiding **Block-128 scaled INT8 prefill RDMA** behind opposite-half GPU compute while keeping lossless **Block-128 INT16 RDMA** for decode (`posted`/`landed` `MTLSharedEvent` seams, bare intermediate `commitBare()` submits, and an on-demand zero-DRAM GPU clock-hold thread for RDMA seams).
  - Attention (`64Q / 8KV`, 48 local 512-window RoPE layers + 16 global NoPE layers), dense L0 MLP, shared experts, and LM head are **TP=2 sharded** across both M5 Ultras; all 256 routed MoE experts across layers `1..63` are **EP=2 sharded** (`[0..128)` on Rank 0, `[128..256)` on Rank 1).
  - **Custom Apple M5 Ultra Metal 4 Kernels:**
    - Full **2.0-8.0 bpw EXL3 Metal 4 kernels** (both `mul1` and `mcg` codebooks, lazy pipeline compilation, flattened `SK=4` `M_TILE=32` prefill tiles) + **on-load `Q4/64` dense quantization** (`TF_ERGO_DENSE_QUANT=q4_64`) with Metal 4 `matmul2d` prefill GEMM (`87-94 TFLOPS`) and fused `ergo_exl3_combine` + 256-thread `ergo_router`.
    - **Direct-KV global FlashAttention-2 prefill** (`ergo_flash_attn_global_m4`, `Br=32/Bc=64`, `66.5 TFLOPS`, `3.32x` faster than shared-memory KV copy) and **0-ULP GQA-8 FlashDecoding split-K** (`ergo_flash_attn_split` + `ergo_flash_attn_reduce`, `7.6x` faster global decode attention at 25K context).
    - **Chunked 1M-context prompt transfer** (`.begin_more` packets up to `1,048,576` tokens), **8 GiB synchronized 2-Mac KV + DSpark prompt cache**, and **OpenRouter/Hermes `reasoning: {"enabled": false}`** support alongside `reasoning_effort: "none"` and `chat_template_kwargs.enable_thinking`.
- **Fused Rank-0 Speculative Drafting ([`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)):**
  - Rank-0-only unsharded Q4/64 affine 5-layer Qwen3 sliding-window drafter (`3.00 GiB` on Rank 0, `0 GiB` on Rank 1, `block_size = 8`, 5 residual taps `[1, 16, 31, 46, 61]`, fused QKV + gate/up Q4 `bfloat4` SwiGLU, Q8 Markov rank-256 sibling tree head, split-K `ergo_dspark_attn_split` for long contexts, `3.1x` faster at 25K) running in a single zero-RDMA command buffer with 0-ULP logical-order tree attention and in-place KV compaction.
- **Multi-Format Checkpoint Support:**
  - Supports **EXL3 `mcg` / `mul1` 2.0-8.0 bpw** (primary: 4.0 bpw `mcg` ~553 GiB; archived reference: 5.0 bpw `mul1` ~678 GiB) and official **MXFP4** ([`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo)) via the same native binary.
- **Upcoming Engine Upgrade (`ergo-metal-showcase` @ `6f9c4c2ce3`, audited for 2-Mac RDMA, pending live re-benchmark):**
  - `recipe.toml` stays pinned to verified `437821fd26` until the next 2-Mac `recipe-harness` run completes. Newer `ergo-metal-showcase` commits (`7c41c06bbf..6f9c4c2ce3`) add cooperative 64x64 NAX EXL3 prefill (`exl3_coop`), register-NAX `Q4`/`Q8` small-M kernels (`ergo_q4_small_m4` / `ergo_q8_small_m4`), `float4` argmax, 64-bit direct-device `BQ=32 x BKV=128` global prefill attention, and opt-in group-32 INT8 global KV (`TF_ERGO_KV_QUANT=i8`) while keeping all `pair != null` TB5 RDMA A/B ping-pong seams intact.

## Hardware Requirements

- **2× Apple M5 Ultra Mac Studio (512 GB unified memory each)** connected via Thunderbolt 5 cable (`rdma_en3`, e.g. `192.0.2.1` ↔ `192.0.2.2`).
- **macOS wired GPU memory limit** raised to at least `471040` MiB (460 GiB; `491520` / 480 GiB tested) on both Macs:
  ```bash
  sudo sysctl iogpu.wired_limit_mb=491520
  ```
- **Keep displays awake on headless/remote Mac Studios:** `mac up` wraps both ranks with `caffeinate -d -i -u` to prevent macOS IOGPU idle clock throttling.
- **MCDMA** built on both Macs (`~/github/MCDMA/build/rpc/libmcdma-fabric.dylib`).
- **~570 GiB free NVMe** on each Mac for the EXL3 4.0 bpw `mcg` checkpoint + `Ergo-dspark` (~700 GiB for 5.0 bpw).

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
4. Start the 2-Mac 1M-context cluster (`TF_ERGO_DENSE_QUANT=q4_64` is enabled by default in `recipe.toml`) and test chat:
   ```bash
   python3 -m mac up
   python3 -m mac status
   python3 -m mac chat "Explain how hybrid TP=2 + EP=2 splits an MoE layer."
   python3 -m mac down
   ```

## Profiles & Environment Overrides

- `serve.profile = "chat"` (default): enables `Amazon-FMR/Ergo-dspark` speculative drafting.
- `serve.profile = "reference"` or `DRAFTS=0`: disables drafting (`--no-drafts`) for lossless parity reference runs.
- `THINKING=0`: disables Ergo reasoning by default (`--no-thinking`). Per-request reasoning toggle works via `reasoning_effort: "none"`, `reasoning: {"enabled": false}`, `thinking: false`, or `chat_template_kwargs: {"enable_thinking": false}`.
- `CONTEXT=1048576` (default): full 1M context (`~338.6 GiB` wired per Mac with `q4_64` dense + 4.0 bpw `mcg` routed experts).
- `TF_ERGO_DENSE_QUANT=q4_64` (default via `serve.extra_env`): quantizes non-MoE dense layers to Q4/64 at load time (set `TF_ERGO_DENSE_QUANT=bf16` to keep untouched BF16 dense weights).
- `TF_ERGO_KV_QUANT=i8` (optional, engine >= `b3467f627b`): halves global KV cache RAM using group-32 symmetric INT8 with `half4` scales for larger concurrent 1M-context batches (default: `bf16`).

## Verification & Qualification

Run recipe unit tests:
```bash
python3 -m unittest discover -s tests -v
```

### EXL3 4.0 bpw (`mcg`) vs. 5.0 bpw (`mul1`) Held-Out Quality Gate

Exact 262,144-vocab FP64 held-out evaluation against `Amazon-FMR/Ergo-bf16` Gold (`65,472` strictly disjoint tokens):

| Checkpoint | Size | Overall KL | Reverse KL | Top-1 Agree | Top-5 Agree | PPL (Gold `5.5434`) | ΔPPL | Report |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **EXL3 `mcg` 4.0 bpw (Primary)** | `553 GiB` | **`0.00811`** (`3.33×` < MXFP4) | `0.00816` | **`96.45%`** (`98.39%` Code) | **`99.979%`** (`100.000%` Code/Tech) | `5.5549` | `+0.206%` | [`eval_report_4.0bpw_mcg.json`](evidence/eval_report_4.0bpw_mcg.json) |
| **EXL3 `mul1` 5.0 bpw (Archived)** | `678 GiB` | `0.00530` (`5.09×` < MXFP4) | `0.00528` | `97.25%` (`98.72%` Code) | `99.992%` (`100.000%` Wiki) | `5.5445` | `+0.019%` | [`eval_report.json`](evidence/eval_report.json) |
| Official Amazon MXFP4 | `583 GiB` | `0.0270` | - | - | - | - | - | Baseline |

### Live 2x M5 Ultra Metal 4 Performance Snapshot (`437821fd2`)

Measured on two 512 GB Apple M5 Ultra Mac Studios over TB5 RDMA (`338.6 GiB` wired per Mac, `28%` system memory free, **`context = 1,048,576`**, `8 GiB` prompt cache, `parallel = 2`, EXL3 4.0 bpw `mcg` + `TF_ERGO_DENSE_QUANT=q4_64` + `Ergo-dspark`):

| Workload | Measured Throughput | Notes |
|---|---|---|
| **Cold Prefill (3.7K / 5.6K / 7.4K / 23K)** | **`1,173 / 1,262 / 1,289 / 1,308 tok/s`** | **`1.96x` faster** than initial `668 tok/s` (`23,069` tok in `17.64s`, `8192`-row A/B ping-pong INT8 RDMA + direct-KV global attention) |
| **Warm Multi-Turn Prompt Cache (`5.6K`)** | **`0.32 s` TTFT** (`13.8x` vs `4.42s` cold) | `5,491 / 5,575` tokens reused (`resumed == again: True`) across 64 KV + 5 DSpark rings |
| **Single-Stream Speculative Decode (Ruler `c=1`)** | **`33.5-40.4 tok/s`** (`35.9` avg vs `26.2` plain, **`1.37x`**) | Lossless `Ergo-dspark` Markov tree drafting (**4/4 EXACT** greedy parity), TTFT `0.15-0.29s` |
| **Long-Context 25K Decode** | **`39.4 tok/s`** | **`2.1x-2.5x` faster** than `15.9-18.6 tok/s` prior to GQA-8 + DSpark split-K decode attention |
| **Concurrent 2-Stream Shared Batching (Ruler `c=2`)** | **`40.1-43.3 agg tok/s`** | `40.1` prose / `43.0` code / `41.2` structured / `43.3` list, TTFT `0.23-0.41s` |
| **10-Question Logic Gate (`workers=2`, Thinking On)** | **`10/10` (`100.0%`)**, `20.0 tok/s` | `0` truncated, `0` `<think>` leaks (`9/10` at `22.6 tok/s` with Thinking Off) |

## Official `recipe-harness` Qualification (`437821fd2`)

Scrubbed evidence bundles exported under [`evidence/4.0bpw-mcg-speed/`](evidence/4.0bpw-mcg-speed/) and [`evidence/4.0bpw-mcg-logic/`](evidence/4.0bpw-mcg-logic/).

### Engineering Progression (`4984a6cd5` → `437821fd2`)

| Run | Engine Commit | Checkpoint / Context | Speculative (Drafted / Plain) | Logic (Thinking On, `w=2`) | Cold Prefill | Structured / Tools | Key Changes |
|---|---|---|---|---|---|---|---|
| [`20261205-204039-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261205-204039-logic/) | `4984a6cd5` | 5.0 bpw `mul1` / 128K | `21.4 / 10.5 tok/s` (`1/4` DIFF) | `10/10` (`7.7 tok/s`) | `~475 tok/s` | `18/18` / `5/5` | Initial Metal 4 + DSpark baseline |
| [`20261205-232640-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261205-232640-logic/) | `44a6fb403` | 5.0 bpw `mul1` / 128K | `19.6 / 10.2 tok/s` (**`4/4`**) | `10/10` (`7.7 tok/s`) | `~480 tok/s` | `18/18` / `5/5` | Barrier fix; unified cold/cached parity; `O(V)` top-1024 sampler; `exl3_fast10_m16` |
| [`20261206-065035-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261206-065035-logic/) | `3f6c93580` | 5.0 bpw `mul1` / 128K | `22.2 / 10.2 tok/s` (**`4/4`**) | `10/10` (`15.7 tok/s`) | `671 tok/s` | `18/18` / `5/5` | Block-128 INT16 RDMA; fused `exl3_combine`; 2-stream shared batching; Markov tree |
| [`20261207-205221-logic`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261207-205221-logic/) + [`20261207-210000-speed`](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261207-210000-speed/) | **`437821fd2`** | **4.0 bpw `mcg` + Q4/64 / 1M** | **`35.9 / 26.2 tok/s`** (**`4/4`**, `40.4` peak) | **`10/10` (`20.0 tok/s`, `0` leaks)** | **`1,308 tok/s`** (`1.96x`) | `18/18` / `3/5` | 2.0-8.0 bpw EXL3 + Q4/64 dense + Q8 Markov DSpark; GQA-8 & DSpark split-K; direct-KV global attention (`3.32x`); INT8 prefill RDMA; 8192-row A/B ping-pong RDMA over 4-slot ring; 1M chunked prompt; OpenRouter `reasoning` toggle |

### Speed Plan (`20261207-210000-speed`, [`evidence/4.0bpw-mcg-speed/`](evidence/4.0bpw-mcg-speed/))

#### `ruler-fresh`
| Users | prose | code | structured | list | first token |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.5 | 37.0 | 40.2 | 33.0 | 0.15-0.28 s |
| 2 | 40.1 | 43.0 | 41.2 | 43.3 | 0.23-0.41 s |

#### `ruler-after`
| Users | prose | code | structured | list | first token |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.6 | 37.0 | 40.4 | 33.7 | 0.16-0.29 s |

#### `turns` & `memory`
| Check | Result |
|---|---|
| `turns` | `resumed == again: True`; cached `5,491 / 5,575` tokens; TTFT resumed **`0.32 s`** vs cold `4.417 s` |
| `memory-idle` / `memory-busy` | `28%` system-wide memory free on rank 0 at full 1M context + 8 GiB prompt cache |

### 10-Question Logic Gate (`20261207-205221-logic`, [`evidence/4.0bpw-mcg-logic/`](evidence/4.0bpw-mcg-logic/))

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/) | [Run `20261207-205221-logic` Dossier](https://bobclawblaw.github.io/recipe-harness/target/ergo-exl3-2x-m5-ultra/20261207-205221-logic/)

- **Thinking Off** (`max_tokens=4,096`): **9/10 (90.0%)** | **22.6 tok/s** | 3,408 completion tokens | 150.8s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **20.0 tok/s** | 6,459 completion tokens | 17,658 reasoning chars | 322.5s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 17.8 tok/s, 62.28s, 1,109 tok) | **PASS** (`3`, 20.3 tok/s, 36.90s, 748 tok, 2,729c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 18.7 tok/s, 6.32s, 118 tok) | **PASS** (`C`, 21.7 tok/s, 14.61s, 317 tok, 1,234c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 21.5 tok/s, 5.07s, 109 tok) | **PASS** (`Bob`, 19.2 tok/s, 30.77s, 590 tok, 1,863c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 21.2 tok/s, 12.91s, 273 tok) | **PASS** (`Delta`, 19.1 tok/s, 38.47s, 733 tok, 2,098c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 20.9 tok/s, 6.41s, 134 tok) | **PASS** (`25`, 18.9 tok/s, 18.80s, 355 tok, 946c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 21.3 tok/s, 9.05s, 193 tok) | **PASS** (`23`, 21.1 tok/s, 18.40s, 388 tok, 656c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 24.8 tok/s, 11.20s, 278 tok) | **PASS** (`68`, 19.1 tok/s, 50.50s, 963 tok, 2,004c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`4`, 6.8 tok/s, 1.02s, 7 tok) | **PASS** (`21`, 18.7 tok/s, 58.09s, 1,086 tok, 3,576c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 33.6 tok/s, 33.41s, 1,122 tok) | **PASS** (`58`, 24.5 tok/s, 41.42s, 1,014 tok, 1,904c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 20.5 tok/s, 3.16s, 65 tok) | **PASS** (`100`, 18.2 tok/s, 14.54s, 265 tok, 648c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ergo-exl3-2x-m5-ultra/dedup-invariant/) |

### Speculative Decoding (`drafted` vs `undrafted`)

- **Speculative Decoding**: Drafted **35.9 tok/s** vs Undrafted **26.2 tok/s** (**1.37x** speedup) | Greedy parity **4/4 EXACT**

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 32.6 | 26.3 | **1.24x** | 0.30s | **EXACT** (`0082b8348e01`) |
| `code` | 36.8 | 26.3 | **1.40x** | 0.42s | **EXACT** (`3251ffad76f0`) |
| `structured` | 38.7 | 26.3 | **1.47x** | 0.43s | **EXACT** (`d23a3257ca64`) |
| `list` | 35.4 | 25.8 | **1.37x** | 0.45s | **EXACT** (`6d9de3330f9e`) |

### Checks

| Check | Result |
|---|---|
| `structured` | **18/18** obey, drafted == plain **12/12**; bad regex → `400` |
| `tools` | **3/5** (`auto`, `required`, `named/thinking` pass; `named` and `named/stream` under thinking-off emitted 4 repeated `book_flight` calls) |
| `vision` | Skipped: model advertises `capabilities.vision = false` (text-only) |
