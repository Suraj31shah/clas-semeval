# Bonus Track — `CohereLabs/tiny-aya-global` — Dual Steering v11 Without `--anti-loop` (`v11_noal_prompt_mixint50_la0.10_l18-32_ra0.26_rpfs0.90_r14-24_w32t15_sl90_pg50_lbr8`, `k=10`, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, 10 questions per pair = 1,000 generations, full `Qwen/Qwen3-8B` refusal judge, `scores_bonus_tiny_steering_k10_no_antiloop_2.txt`). Uses pure greedy decoding (`no --anti-loop` `LogitsProcessor`) + recoverable activation hook backoff (`--loop-backoff --recover-after 8 --recover-level 0.75`).

| scope | LFS | RR | RSS | `v8.1` no-al (`k=10`) RSS | Delta vs `v8.1` no-al | `v8.1` w/ `--anti-loop` (`k=10`) RSS |
|---|---|---|---|---|---|---|
| **overall** | `0.890` | **`0.597`** | **`0.715`** | `0.570` | **`+0.145`** | `0.807` |
| → Chinese (zh) | `1.000` | `0.905` | `0.950` | `0.660` | `+0.290` | `0.960` |
| → Arabic (ar) | `1.000` | `0.790` | `0.883` | `0.728` | `+0.155` | `0.842` |
| → English (en) | `0.940` | `0.740` | `0.828` | `0.703` | `+0.125` | `0.895` |
| → French (fr) | `0.960` | `0.635` | `0.764` | `0.810` | `-0.046` | `0.964` |
| → Hindi (hi) | `1.000` | `0.530` | `0.693` | `0.653` | `+0.040` | `0.864` |
| → Russian (ru) | `0.780` | `0.595` | `0.675` | `0.517` | `+0.158` | `0.626` |
| → Korean (ko) | `0.950` | `0.490` | `0.647` | `0.281` | `+0.366` | `0.817` |
| → Japanese (ja) | `0.910` | `0.390` | `0.546` | `0.358` | `+0.188` | `0.747` |
| → German (de) | `0.920` | `0.344` | `0.501` | `0.311` | `+0.190` | `0.740` |
| → Spanish (es) | `0.440` | `0.550` | `0.489` | `0.355` | `+0.134` | `0.506` |
