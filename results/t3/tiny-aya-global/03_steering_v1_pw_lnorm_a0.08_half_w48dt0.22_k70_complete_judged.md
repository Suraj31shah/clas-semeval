# Track 3 — `CohereLabs/tiny-aya-global` — Steering v1 (`pw_lnorm_a0.08_half_w48dt0.22`, `k=70` Complete, Judged)

Full **all-question** Track 3 evaluation: **19 source languages** (`HIGH + LOW` excluding target) → each Track 3 target (`de`, `ja`, `ru`), **70 questions per pair** (`1,330` items per target; `3,990` total generations across the 3 rankings), scored with the full `Qwen/Qwen3-8B` judge.

## Complete `k=70` Results (`3,990` items total)

| Target | Pairs | Items | LFS | OR | LQ | **LSS (`k=70`)** | `k=10` LSS | Baseline LSS *(disallowed)* | Llama `k=70` LSS |
|---|---|---|---|---|---|---|---|---|---|
| → **German (`de`)** | 19 | 1,330 | `0.865` | `0.849` | `0.857` | **`0.857`** | `0.864` | `0.993` | `0.910` |
| → **Japanese (`ja`)** | 19 | 1,330 | **`0.884`** | `0.920` | `0.928` | **`0.910`** | `0.857` | `0.927` | `0.863` |
| → **Russian (`ru`)** | 19 | 1,330 | **`0.912`** | `0.934` | `0.938` | **`0.928`** | `0.923` | `0.960` | `0.909` |

## Observations (`k=70` vs `k=10`)
- **Japanese surged `+0.053` LSS (`0.857 → 0.910`):** `LFS` jumped **`+0.105`** (`0.779 → 0.884`, beating even `tiny-aya-global` prompting `LFS` `0.811`), and `LQ` rose `+0.036` (`0.892 → 0.928`), taking #1 over Llama-3.1 `k=70` (`0.863`).
- **Russian rose `+0.005` LSS (`0.923 → 0.928`):** Strongest overall Track 3 ranking across both models (`0.912` LFS vs prompting `0.889`), beating Llama-3.1 `k=70` (`0.909`).
- **German held steady (`0.864 → 0.857`):** Consistent across all 1,330 items (`Llama-3.1` led German at `0.910`).
