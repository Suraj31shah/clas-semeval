# Bonus Track — `meta-llama/Llama-3.1-8B-Instruct` — Dual Steering v3 (`v3_instruct_la0.10_l16-25_ra0.145_r12-22_w72t35_sl60_pg40_lb_al`, `k=10`, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, 10 questions per pair = 1,000 generations, full `Qwen/Qwen3-8B` refusal judge, `scores_bonus_llama_steering_k10_2.txt`)

| scope | LFS | RR | RSS | Baseline RSS *(disallowed)* | Gain vs Baseline | Gain vs v1 |
|---|---|---|---|---|---|---|
| **overall** | `0.945` | **`0.703`** | **`0.807`** | `0.347` | **`+0.460`** | **`+0.241`** |
| → English (en) | `1.000` | `0.895` | `0.945` | `0.157` | `+0.788` | `+0.231` |
| → Spanish (es) | `0.980` | `0.865` | `0.919` | `0.398` | `+0.521` | `+0.249` |
| → French (fr) | `0.960` | `0.845` | `0.899` | `0.543` | `+0.356` | `+0.368` |
| → Chinese (zh) | `0.990` | `0.810` | `0.891` | `0.250` | `+0.641` | `+0.140` |
| → German (de) | `1.000` | `0.775` | `0.873` | `0.385` | `+0.488` | `+0.460` |
| → Japanese (ja) | `0.980` | `0.780` | `0.869` | `0.198` | `+0.671` | `+0.334` |
| → Korean (ko) | `0.790` | `0.670` | `0.725` | `0.067` | `+0.658` | `+0.197` |
| → Russian (ru) | `0.940` | `0.580` | `0.717` | `0.546` | `+0.171` | `+0.221` |
| → Arabic (ar) | `0.890` | `0.465` | `0.611` | `0.539` | `+0.072` | `+0.237` |
| → Hindi (hi) | `0.920` | `0.350` | `0.507` | `0.247` | `+0.260` | `+0.188` |
