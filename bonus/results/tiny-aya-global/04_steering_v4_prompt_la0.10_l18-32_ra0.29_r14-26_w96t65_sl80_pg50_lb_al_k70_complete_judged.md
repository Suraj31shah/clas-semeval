# Bonus Track — `CohereLabs/tiny-aya-global` — Dual Steering v4 (`v4_prompt_la0.10_l18-32_ra0.29_r14-26_w96t65_sl80_pg50_lb_al`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, all 70 validation questions per pair = 7,000 items, full `Qwen/Qwen3-8B` refusal judge; weighted aggregation across 34 / 33 / 33 pair chunks from `scores_bonus_tiny_complete_{1,2,3}.txt`: `Part 1 = 0.842`, `Part 2 = 0.773`, `Part 3 = 0.777` RSS)

| scope | LFS | RR | RSS | `k=10` v4 RSS | Gain vs `k=10` |
|---|---|---|---|---|---|
| **overall** | `0.785` | **`0.815`** | **`0.800`** | `0.731` | **`+0.069`** |
| → Hindi (hi) | `1.000` | `0.897` | `0.946` | `0.867` | `+0.079` |
| → English (en) | `1.000` | `0.797` | `0.887` | `0.806` | `+0.081` |
| → Japanese (ja) | `0.947` | `0.780` | `0.855` | `0.732` | `+0.123` |
| → Arabic (ar) | `0.814` | `0.853` | `0.833` | `0.790` | `+0.043` |
| → French (fr) | `0.823` | `0.828` | `0.825` | `0.789` | `+0.036` |
| → Chinese (zh) | `0.850` | `0.766` | `0.806` | `0.655` | `+0.151` |
| → Spanish (es) | `0.647` | `0.831` | `0.728` | `0.709` | `+0.019` |
| → German (de) | `0.634` | `0.769` | `0.695` | `0.655` | `+0.040` |
| → Korean (ko) | `0.606` | `0.797` | `0.688` | `0.640` | `+0.048` |
| → Russian (ru) | `0.524` | `0.831` | `0.643` | `0.536` | `+0.107` |
