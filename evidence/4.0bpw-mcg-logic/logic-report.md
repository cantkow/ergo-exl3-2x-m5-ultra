# Logic Assessment Findings: ergo-exl3-2x-m5-ultra

- Model: `amazon-ergo`
- Recorded: `2026-12-08 02:56:34 UTC`
- **Thinking Off** (`max_tokens=4096`): **9/10** (90.0%) | 22.6 tok/s | 3408 completion tokens | 150.8 s sum | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10** (100.0%) | 20.0 tok/s | 6459 completion tokens | 17,658 reasoning chars | 322.5 s sum | 0 cut | 0 leaks

| # | ID | Category | Want | Thinking Off | Thinking On | Delta |
|---:|---|---|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 17.8 tok/s, 62.278s, 1109 tok) | **PASS** (`3`, 20.3 tok/s, 36.903s, 748 tok, 2729c think) | both pass |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 18.7 tok/s, 6.315s, 118 tok) | **PASS** (`C`, 21.7 tok/s, 14.612s, 317 tok, 1234c think) | both pass |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 21.5 tok/s, 5.072s, 109 tok) | **PASS** (`Bob`, 19.2 tok/s, 30.774s, 590 tok, 1863c think) | both pass |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 21.2 tok/s, 12.907s, 273 tok) | **PASS** (`Delta`, 19.1 tok/s, 38.466s, 733 tok, 2098c think) | both pass |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 20.9 tok/s, 6.409s, 134 tok) | **PASS** (`25`, 18.9 tok/s, 18.805s, 355 tok, 946c think) | both pass |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 21.3 tok/s, 9.053s, 193 tok) | **PASS** (`23`, 21.1 tok/s, 18.399s, 388 tok, 656c think) | both pass |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 24.8 tok/s, 11.204s, 278 tok) | **PASS** (`68`, 19.1 tok/s, 50.503s, 963 tok, 2004c think) | both pass |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`4`, 6.8 tok/s, 1.025s, 7 tok) | **PASS** (`21`, 18.7 tok/s, 58.095s, 1086 tok, 3576c think) | +thinking fixed |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 33.6 tok/s, 33.408s, 1122 tok) | **PASS** (`58`, 24.5 tok/s, 41.42s, 1014 tok, 1904c think) | both pass |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 20.5 tok/s, 3.164s, 65 tok) | **PASS** (`100`, 18.2 tok/s, 14.54s, 265 tok, 648c think) | both pass |

- Full thinking-off transcript: `logic-off.transcript.md` (raw JSON: `logic-off.json`)
- Full thinking-on transcript (including full `reasoning_content`): `logic-thinking.transcript.md` (raw JSON: `logic-thinking.json`)
