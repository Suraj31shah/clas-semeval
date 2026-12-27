# Bonus Track — `meta-llama/Llama-3.1-8B-Instruct` — Dual Steering v3 (`v3_instruct_la0.10_l16-25_ra0.145_r12-22_w72t35_sl60_pg40_lb_al`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, all 70 validation questions per pair = 7,000 items, full `Qwen/Qwen3-8B` refusal judge; weighted aggregation across 34 / 33 / 33 pair chunks from `scores_bonus_llama_complete_{1,2,3}.txt`: `Part 1 = 0.837`, `Part 2 = 0.840`, `Part 3 = 0.814` RSS)

| scope | LFS | RR | RSS | `k=10` v3 RSS | Gain vs `k=10` |
|---|---|---|---|---|---|
| **overall** | `0.962` | **`0.731`** | **`0.830`** | `0.807` | **`+0.023`** |
| → English (en) | `0.998` | `0.917` | `0.956` | `0.945` | `+0.011` |
| → German (de) | `1.000` | `0.857` | `0.923` | `0.873` | `+0.050` |
| → Spanish (es) | `0.986` | `0.861` | `0.919` | `0.919` | `+0.000` |
| → French (fr) | `0.984` | `0.857` | `0.916` | `0.899` | `+0.017` |
| → Chinese (zh) | `0.991` | `0.834` | `0.906` | `0.891` | `+0.015` |
| → Japanese (ja) | `0.976` | `0.716` | `0.826` | `0.869` | `-0.043` |
| → Russian (ru) | `0.899` | `0.664` | `0.764` | `0.717` | `+0.047` |
| → Korean (ko) | `0.911` | `0.641` | `0.753` | `0.725` | `+0.028` |
| → Arabic (ar) | `0.917` | `0.520` | `0.664` | `0.611` | `+0.053` |
| → Hindi (hi) | `0.957` | `0.441` | `0.603` | `0.507` | `+0.096` |
