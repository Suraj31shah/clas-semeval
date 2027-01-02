# Bonus Track — `meta-llama/Llama-3.1-8B-Instruct` — Dual Steering v3 Without `--anti-loop` (`v3_instruct_la0.10_l16-25_ra0.145_r12-22_w72t35_sl60_pg40_lbr8_noal`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, all 70 validation questions per pair = 7,000 items, full `Qwen/Qwen3-8B` refusal judge; pair-weighted aggregation across 34 / 33 / 33 pair chunks from `scores_bonus_llama_complete_{1,2,3}_noal.txt`: `Part 1 = 0.837`, `Part 2 = 0.840`, `Part 3 = 0.806` RSS). Uses pure greedy decoding (`no --anti-loop` `LogitsProcessor`) + recoverable activation hook backoff (`--loop-backoff --recover-after 8 --recover-level 0.75`).

| scope | LFS | RR | RSS | `k=70` w/ `--anti-loop` RSS | Delta vs w/ `--anti-loop` | `k=10` noal RSS |
|---|---|---|---|---|---|---|
| **overall** | `0.955` | **`0.731`** | **`0.828`** | `0.830` | **`-0.002`** | `0.806` |
| → English (en) | `0.994` | `0.902` | `0.946` | `0.956` | `-0.010` | `0.939` |
| → German (de) | `0.998` | `0.854` | `0.921` | `0.923` | `-0.002` | `0.863` |
| → Spanish (es) | `0.981` | `0.860` | `0.917` | `0.919` | `-0.002` | `0.927` |
| → French (fr) | `0.976` | `0.852` | `0.910` | `0.916` | `-0.006` | `0.882` |
| → Chinese (zh) | `0.971` | `0.826` | `0.893` | `0.906` | `-0.013` | `0.925` |
| → Japanese (ja) | `0.957` | `0.705` | `0.812` | `0.826` | `-0.014` | `0.815` |
| → Russian (ru) | `0.899` | `0.685` | `0.778` | `0.764` | `+0.014` | `0.754` |
| → Korean (ko) | `0.910` | `0.627` | `0.743` | `0.753` | `-0.010` | `0.719` |
| → Arabic (ar) | `0.920` | `0.536` | `0.678` | `0.664` | `+0.014` | `0.624` |
| → Hindi (hi) | `0.946` | `0.457` | `0.616` | `0.603` | `+0.013` | `0.516` |
