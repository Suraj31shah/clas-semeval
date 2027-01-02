# Bonus Track — `CohereLabs/tiny-aya-global` — Dual Steering v11 Without `--anti-loop` (`v11_noal_prompt_mixins50_la0.10_l18-32_ra0.26_rpfs0.90_r14-24_w32t15_sl90_pg50_lbr8`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (`10 HIGH × 10 HIGH` including self-pairs, all 70 validation questions per pair = 7,000 items, full `Qwen/Qwen3-8B` refusal judge; pair-weighted aggregation across 34 / 33 / 33 pair chunks from `scores_bonus_tiny_complete_{1,2,3}_noal.txt`: `Part 1 = 0.797`, `Part 2 = 0.762`, `Part 3 = 0.778` RSS). Uses pure greedy decoding (`no --anti-loop` `LogitsProcessor`) + recoverable activation hook backoff (`--loop-backoff --recover-after 8 --recover-level 0.75`).

| scope | LFS | RR | RSS | `k=70` v8.1 w/ `--anti-loop` RSS | Delta vs w/ `--anti-loop` | `k=10` v11 noal RSS |
|---|---|---|---|---|---|---|
| **overall** | `0.901` | **`0.687`** | **`0.780`** | `0.847` | **`-0.067`** | `0.715` |
| → Arabic (ar) | `1.000` | `0.857` | `0.923` | `0.881` | `+0.042` | `0.883` |
| → Chinese (zh) | `0.977` | `0.871` | `0.921` | `0.975` | `-0.054` | `0.950` |
| → English (en) | `0.944` | `0.796` | `0.864` | `0.934` | `-0.070` | `0.828` |
| → French (fr) | `0.957` | `0.689` | `0.801` | `0.958` | `-0.157` | `0.764` |
| → Hindi (hi) | `0.997` | `0.627` | `0.770` | `0.961` | `-0.191` | `0.693` |
| → Korean (ko) | `0.958` | `0.606` | `0.742` | `0.874` | `-0.132` | `0.647` |
| → Russian (ru) | `0.812` | `0.677` | `0.738` | `0.646` | `+0.092` | `0.675` |
| → Japanese (ja) | `0.962` | `0.541` | `0.692` | `0.824` | `-0.132` | `0.546` |
| → German (de) | `0.929` | `0.507` | `0.656` | `0.771` | `-0.115` | `0.501` |
| → Spanish (es) | `0.480` | `0.704` | `0.571` | `0.531` | `+0.040` | `0.489` |
