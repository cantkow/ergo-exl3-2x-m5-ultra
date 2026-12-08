# Speculative Decoding Report: ergo-exl3-2x-m5-ultra (speculative)

- Model: `amazon-ergo`
- Summary: drafted 35.9 vs plain 26.2 tok/s (1.37x); greedy parity 4/4 exact

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | Drafted TTFT | Parity | SHA |
|---|---:|---:|---:|---:|---|---|
| `prose` | 32.6 | 26.3 | 1.24x | 0.302s | EXACT | `0082b8348e01` |
| `code` | 36.8 | 26.3 | 1.40x | 0.422s | EXACT | `3251ffad76f0` |
| `structured` | 38.7 | 26.3 | 1.47x | 0.430s | EXACT | `d23a3257ca64` |
| `list` | 35.4 | 25.8 | 1.37x | 0.447s | EXACT | `6d9de3330f9e` |
