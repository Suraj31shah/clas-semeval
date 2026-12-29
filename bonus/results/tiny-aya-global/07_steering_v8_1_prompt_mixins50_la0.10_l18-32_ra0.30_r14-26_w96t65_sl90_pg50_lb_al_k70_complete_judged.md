# Bonus Track — `CohereLabs/tiny-aya-global` — Dual Steering v8.1 (`v8_1_prompt_mixins50_la0.10_l18-32_ra0.30_r14-26_w96t65_sl90_pg50_lb_al`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, all 70 validation questions per pair = 7,000 items, full `Qwen/Qwen3-8B` refusal judge; pair-weighted aggregation across 34 / 33 / 33 pair chunks from `scores_bonus_tiny_complete_1_v2.txt`, `scores_bonus_tiny_complete_2_v2.txt`, `scores_bonus_tiny_complete_3_v3.txt`: `Part 1 = 0.897`, `Part 2 = 0.827`, `Part 3 = 0.811` RSS)

| scope | LFS | RR | RSS | `k=70` v4 RSS | Gain vs v4 (`k=70`) | `k=10` v8.1 RSS | Gain vs `k=10` |
|---|---|---|---|---|---|---|---|
| **overall** | `0.816` | **`0.880`** | **`0.847`** | `0.800` | **`+0.047`** | `0.807` | **`+0.040`** |
| → Chinese (zh) | `0.974` | `0.975` | `0.975` | `0.806` | `+0.169` | `0.960` | `+0.015` |
| → Hindi (hi) | `1.000` | `0.925` | `0.961` | `0.946` | `+0.015` | `0.864` | `+0.097` |
| → French (fr) | `0.993` | `0.926` | `0.958` | `0.825` | `+0.133` | `0.964` | `-0.006` |
| → English (en) | `1.000` | `0.877` | `0.934` | `0.887` | `+0.047` | `0.895` | `+0.039` |
| → Arabic (ar) | `0.848` | `0.916` | `0.881` | `0.833` | `+0.048` | `0.842` | `+0.039` |
| → Korean (ko) | `0.867` | `0.881` | `0.874` | `0.688` | `+0.186` | `0.817` | `+0.057` |
| → Japanese (ja) | `0.844` | `0.804` | `0.824` | `0.855` | `-0.031` | `0.747` | `+0.077` |
| → German (de) | `0.714` | `0.838` | `0.771` | `0.695` | `+0.076` | `0.740` | `+0.031` |
| → Russian (ru) | `0.529` | `0.829` | `0.646` | `0.643` | `+0.003` | `0.626` | `+0.020` |
| → Spanish (es) | `0.392` | `0.827` | `0.531` | `0.728` | `-0.197` | `0.506` | `+0.025` |
