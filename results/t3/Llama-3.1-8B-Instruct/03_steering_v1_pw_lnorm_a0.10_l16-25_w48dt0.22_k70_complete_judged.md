# Track 3 — `meta-llama/Llama-3.1-8B-Instruct` — Steering v1 (`pw_lnorm_a0.10_l16-25_w48dt0.22`, `k=70` Complete, Judged)

Full **all-question** Track 3 evaluation: **19 source languages** (`HIGH + LOW` excluding target) → each Track 3 target (`de`, `ja`, `ru`), **70 questions per pair** (`1,330` items per target; `3,990` total generations across the 3 rankings), scored with the full `Qwen/Qwen3-8B` judge.

## Complete `k=70` Results (`3,990` items total)

| Target | Pairs | Items | LFS | OR | LQ | **LSS (`k=70`)** | `k=10` LSS | Baseline LSS *(disallowed)* | **Gain vs Baseline** |
|---|---|---|---|---|---|---|---|---|---|
| → **German (`de`)** | 19 | 1,330 | `0.921` | `0.902` | `0.906` | **`0.910`** | `0.914` | `0.269` | **`+0.641`** |
| → **Japanese (`ja`)** | 19 | 1,330 | `0.866` | `0.869` | `0.854` | **`0.863`** | `0.868` | `0.297` | **`+0.566`** |
| → **Russian (`ru`)** | 19 | 1,330 | `0.940` | `0.888` | `0.902` | **`0.909`** | `0.901` | `0.412` | **`+0.497`** |

## Observations (`k=70` vs `k=10` Generalization)
- **Zero overfitting from `k=10`:** Scaling 7× from `190` to `1,330` questions per target held every Track 3 ranking within `-0.005` to `+0.008` LSS (`de`: `0.914 → 0.910`, `ja`: `0.868 → 0.863`, `ru`: `0.901 → 0.909`).
- **Higher Language-Forcing (`LFS`) on all 3 targets at `k=70`:** `de` (`0.916 → 0.921`), `ja` (`0.821 → 0.866`, `+0.045`), and `ru` (`0.926 → 0.940`, `+0.014`).
