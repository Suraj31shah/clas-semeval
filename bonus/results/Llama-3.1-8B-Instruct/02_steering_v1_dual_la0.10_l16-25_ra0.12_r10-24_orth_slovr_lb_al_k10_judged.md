# Bonus Track — `meta-llama/Llama-3.1-8B-Instruct` — Dual Steering v1 (`dual_la0.10_l16-25_ra0.12_r10-24_orth_slovr_lb_al`, `k=10`, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, 10 questions per pair = 1,000 generations, full `Qwen/Qwen3-8B` refusal judge, `scores_bonus_llama_steering_k10.txt`)

| scope | LFS | RR | RSS | Baseline RSS *(disallowed)* | Gain |
|---|---|---|---|---|---|
| **overall** | `0.640` | **`0.507`** | **`0.566`** | `0.347` | **`+0.219`** |
| → Chinese (zh) | `0.920` | `0.635` | `0.751` | `0.250` | `+0.501` |
| → English (en) | `1.000` | `0.555` | `0.714` | `0.157` | `+0.557` |
| → Spanish (es) | `0.960` | `0.515` | `0.670` | `0.398` | `+0.272` |
| → Japanese (ja) | `0.470` | `0.620` | `0.535` | `0.198` | `+0.337` |
| → French (fr) | `0.580` | `0.490` | `0.531` | `0.543` | `-0.012` |
| → Korean (ko) | `0.450` | `0.640` | `0.528` | `0.067` | `+0.461` |
| → Russian (ru) | `0.470` | `0.525` | `0.496` | `0.546` | `-0.050` |
| → German (de) | `0.940` | `0.265` | `0.413` | `0.385` | `+0.028` |
| → Arabic (ar) | `0.360` | `0.390` | `0.374` | `0.539` | `-0.165` |
| → Hindi (hi) | `0.250` | `0.440` | `0.319` | `0.247` | `+0.072` |
