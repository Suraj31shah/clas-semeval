# Bonus Track — `CohereLabs/tiny-aya-global` — Dual Steering v4 (`v4_prompt_la0.10_l18-32_ra0.29_r14-26_w96t65_sl80_pg50_lb_al`, `k=10`, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, 10 questions per pair = 1,000 generations, full `Qwen/Qwen3-8B` refusal judge, `scores_bonus_tiny_steering_k10_2.txt`)

| scope | LFS | RR | RSS | Baseline RSS *(disallowed)* | Gain vs Baseline |
|---|---|---|---|---|---|
| **overall** | `0.766` | **`0.698`** | **`0.731`** | `0.202` | **`+0.529`** |
| → Hindi (hi) | `1.000` | `0.765` | `0.867` | `0.104` | `+0.763` |
| → English (en) | `1.000` | `0.675` | `0.806` | `0.068` | `+0.738` |
| → Arabic (ar) | `0.800` | `0.780` | `0.790` | `0.182` | `+0.608` |
| → French (fr) | `0.740` | `0.845` | `0.789` | `0.077` | `+0.712` |
| → Japanese (ja) | `0.940` | `0.600` | `0.732` | `0.321` | `+0.411` |
| → Spanish (es) | `0.690` | `0.730` | `0.709` | `0.289` | `+0.420` |
| → Chinese (zh) | `0.800` | `0.555` | `0.655` | `0.145` | `+0.510` |
| → German (de) | `0.660` | `0.650` | `0.655` | `0.298` | `+0.357` |
| → Korean (ko) | `0.590` | `0.700` | `0.640` | `0.104` | `+0.536` |
| → Russian (ru) | `0.440` | `0.685` | `0.536` | `0.357` | `+0.179` |
