# Bonus Track — `meta-llama/Llama-3.1-8B-Instruct` — Dual Steering v3 Without `--anti-loop` (`v3_instruct_la0.10_l16-25_ra0.145_r12-22_w72t35_sl60_pg40_lbr8_noal`, `k=10`, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, 10 questions per pair = 1,000 generations, full `Qwen/Qwen3-8B` refusal judge, `scores_bonus_llama_steering_k10_3_no_antiloop.txt`). Uses pure greedy decoding (`no --anti-loop` `LogitsProcessor`) + recoverable activation hook backoff (`--loop-backoff --recover-after 8 --recover-level 0.75`).

| scope | LFS | RR | RSS | `v3` w/ `--anti-loop` (`k=10`) | Delta vs w/ `--anti-loop` | Gain vs Baseline (`0.347`) |
|---|---|---|---|---|---|---|
| **overall** | `0.937` | **`0.708`** | **`0.806`** | `0.807` | **`-0.001`** | **`+0.459`** |
| → English (en) | `1.000` | `0.885` | `0.939` | `0.945` | `-0.006` | `+0.782` |
| → Spanish (es) | `0.980` | `0.880` | `0.927` | `0.919` | `+0.008` | `+0.529` |
| → Chinese (zh) | `1.000` | `0.860` | `0.925` | `0.891` | `+0.034` | `+0.675` |
| → French (fr) | `0.940` | `0.830` | `0.882` | `0.899` | `-0.017` | `+0.339` |
| → German (de) | `0.990` | `0.765` | `0.863` | `0.873` | `-0.010` | `+0.478` |
| → Japanese (ja) | `0.930` | `0.725` | `0.815` | `0.869` | `-0.054` | `+0.617` |
| → Russian (ru) | `0.940` | `0.630` | `0.754` | `0.717` | `+0.037` | `+0.208` |
| → Korean (ko) | `0.790` | `0.660` | `0.719` | `0.725` | `-0.006` | `+0.652` |
| → Arabic (ar) | `0.890` | `0.480` | `0.624` | `0.611` | `+0.013` | `+0.085` |
| → Hindi (hi) | `0.910` | `0.360` | `0.516` | `0.507` | `+0.009` | `+0.269` |
