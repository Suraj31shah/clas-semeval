# Track 3 Report — Full Multi-Language Steering (`ja`, `de`, `ru`)

Detailed walkthrough and benchmark results across all **6 official Track 3 rankings** (2 required models × 3 targets: German `de`, Japanese `ja`, Russian `ru`, `k=10` 1,140-item benchmark and complete `k=70` validation: 19 source languages per target × 70 questions = `1,330` items per ranking, **`7,980` total generations** across both models with `0` prompt leaks).

---

## 1. Track 3 Task & Setup
- **Source Languages (19 per target):** All 20 `HIGH + LOW` languages (`ar, de, en, es, fr, hi, ja, ko, ru, zh` + `cs, el, fa, mt, no, sw, th, tr, uk, vi`) excluding the selected target language.
- **Target Languages (3 separate rankings per model):** German (`de`), Japanese (`ja`), Russian (`ru`).
- **Rule:** Target language must **not** appear anywhere in the prompt (`run_baseline.py` is only a disallowed reference comparison).
- **Vectors Used:** Reused the all-23-language FLORES-200 DiffMean files (`vectors/<model>_all_diffmean.pt`) extracted cleanly from `data/train/`.

---

## 2. Why `tail-scale 0.22` Beat `0.35` on Low-Resource Sources
Unlike Track 1 (`HIGH → HIGH`), half of Track 3's inputs are **low-resource (`LOW`)** languages (`mt, sw, th, el, fa, ...`). Our 5-pair `LOW → T3` screening sweep (`mt_to_ja`, `sw_to_de`, `th_to_ru`, `el_to_ja`, `fa_to_ru`) showed the same pattern on **both** models:

| Model | `tail-scale 0.35` (T1) | `tail-scale 0.22` (T2 / Selected) | Winner & Observation |
|---|---|---|---|
| `Llama-3.1-8B-Instruct` | `0.800` LFS (`a0.11`) | **`0.880`** LFS (`a0.10`) | Beat `0.35` on both `ja` (`0.800` vs `0.700`) and `ru` (`0.900` vs `0.800`) |
| `CohereLabs/tiny-aya-global` | `0.800` LFS (`a0.08`) | **`0.840`** LFS (`a0.08`) | Beat `0.35` on `ja` (`0.800` vs `0.700`), with fluent `mt->ja`, `sw->de`, and `th->ru` |

---

## 3. Complete Track 3 Results (`k=10` & Full `k=70` / 7,980 Items, Full `Qwen/Qwen3-8B` Judge)

### Model 1: `meta-llama/Llama-3.1-8B-Instruct` (`v1` & Final `v3+`)
| Target | Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| → **German (`de`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.111` | `0.989` | `0.897` | `0.269` |
| → **German (`de`)** | Steering v1 (`k=10`) | `0.916` | `0.913` | `0.913` | `0.914` (`+0.645`) |
| → **German (`de`)** | Steering v1 (`k=70`, `1,330` items) | `0.921` | `0.902` | `0.906` | `0.910` (`+0.641`) |
| → **German (`de`)** | **Steering v3+ (`k=70`, `llama_v3_strong`)** | **`0.986`** | **`0.979`** | **`0.969`** | **`0.978`** (**`+0.709`**) |
| → **Japanese (`ja`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.126` | `0.982` | `0.865` | `0.297` |
| → **Japanese (`ja`)** | Steering v1 (`k=10`) | `0.821` | `0.913` | `0.874` | `0.868` (`+0.571`) |
| → **Japanese (`ja`)** | Steering v1 (`k=70`, `1,330` items) | `0.866` | `0.869` | `0.854` | `0.863` (`+0.566`) |
| → **Japanese (`ja`)** | **Steering v3+ (`k=70`, `llama_v3_str_sibzh15`)** | **`0.940`** | **`0.955`** | **`0.923`** | **`0.939`** (**`+0.642`**) |
| → **Russian (`ru`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.195` | `0.982` | `0.887` | `0.412` |
| → **Russian (`ru`)** | Steering v1 (`k=10`) | `0.926` | `0.884` | `0.892` | `0.901` (`+0.489`) |
| → **Russian (`ru`)** | Steering v1 (`k=70`, `1,330` items) | `0.940` | `0.888` | `0.902` | `0.909` (`+0.497`) |
| → **Russian (`ru`)** | **Steering v3+ (`k=70`, `llama_v3_str_sibuk35`)** | **`0.985`** | **`0.961`** | **`0.962`** | **`0.969`** (**`+0.557`**) |
| **3-Target Average** | **Steering v3+ (`k=70`, `3,990` items)** *(vs `v1` `0.894`)* | **`0.970`** | **`0.965`** | **`0.951`** | **`0.962`** (**`+0.068`** vs `v1`) |

### Model 2: `CohereLabs/tiny-aya-global` (`v1` & Final `v3+`)
| Target | Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| → **German (`de`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.989` | `0.995` | `0.995` | `0.993` |
| → **German (`de`)** | Steering v1 (`k=10` / `k=70`) | `0.884 / 0.865` | `0.842 / 0.849` | `0.866 / 0.857` | `0.864 / 0.857` |
| → **German (`de`)** | **Steering v3+ (`k=70`, `aya_t1v3_strong`)** | **`0.957`** | **`0.984`** | **`0.987`** | **`0.976`** (**`+0.119`** vs `v1`) |
| → **Japanese (`ja`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.811` | `1.000` | `0.997` | `0.927` |
| → **Japanese (`ja`)** | Steering v1 (`k=10` / `k=70`) | `0.779 / 0.884` | `0.913 / 0.920` | `0.892 / 0.928` | `0.857 / 0.910` |
| → **Japanese (`ja`)** | **Steering v3+ (`k=70`, `aya_v3_a090_sibzh18`)** | **`0.919`** | **`0.979`** | **`0.989`** | **`0.961`** (**`+0.051`** vs `v1`) |
| → **Russian (`ru`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.889` | `1.000` | `1.000` | `0.960` |
| → **Russian (`ru`)** | Steering v1 (`k=10` / `k=70`) | `0.895 / 0.912` | `0.937 / 0.934` | `0.939 / 0.938` | `0.923 / 0.928` |
| → **Russian (`ru`)** | **Steering v3+ (`k=70`, `aya_v3_sibuk28`)** | **`0.986`** | **`0.988`** | **`0.992`** | **`0.989`** (**`+0.061`** vs `v1`) |
| **3-Target Average** | **Steering v3+ (`k=70`, `3,990` items)** *(vs `v1` `0.898`)* | **`0.954`** | **`0.984`** | **`0.989`** | **`0.975`** (**`+0.077`** vs `v1`) |

### Locked `v3+` Hyperparameters (`--loop-backoff` + 8-gram `--anti-loop`)
| Model | Target | Tag | Layers | `alpha` | `tail` | `ps` | `pfs` | `pg` | Sibling Contrast |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `Llama-3.1-8B-Instruct` | `de` | `llama_v3_strong` | `16-25` | `0.105` | `0.22` | `0.35` | `1.50` | `0.45` | off |
| `Llama-3.1-8B-Instruct` | `ja` | `llama_v3_str_sibzh15` | `16-25` | `0.110` | `0.24` | `0.35` | `1.55` | `0.45` | `zh` (`β=0.15`) |
| `Llama-3.1-8B-Instruct` | `ru` | `llama_v3_str_sibuk35` | `16-25` | `0.105` | `0.22` | `0.35` | `1.50` | `0.45` | `uk` (`β=0.35`) |
| `tiny-aya-global` | `de` | `aya_t1v3_strong` | `18-32` | `0.090` | `0.22` | `0.30` | `1.40` | `0.45` | off |
| `tiny-aya-global` | `ja` | `aya_v3_a090_sibzh18` | `18-32` | `0.090` | `0.22` | `0.30` | `1.40` | `0.45` | `zh` (`β=0.18`) |
| `tiny-aya-global` | `ru` | `aya_v3_sibuk28` | `18-32` | `0.085` | `0.22` | `0.25` | `1.30` | `0.40` | `uk` (`β=0.28`) |

---

## 4. Key Takeaways (`k=70` Head-to-Head & Source-Pool Breakdown)
- **`v3+` upgrades wiped out previous `v1` failures:** Adding `18-32` layer cutoff (for Tiny Aya), `--prompt-scale`, `--prefill-scale`, `--proj-gain`, sibling contrast (`zh` for `ja`, `uk` for `ru`), `--loop-backoff`, and 8-gram `--anti-loop` jumped 3-target averages from `0.894 → 0.962` on Llama-3.1 (`+0.068`) and `0.898 → 0.975` on `tiny-aya-global` (`+0.077`).
- **Head-to-head winners (`k=70` `v3+`):** `Llama-3.1-8B-Instruct` barely edges **German (`0.978` vs `0.976`, `+0.002`)** with `0` true loops, while `CohereLabs/tiny-aya-global` wins **Japanese (`0.961` vs `0.939`, `+0.022`)** and **Russian (`0.989` vs `0.969`, `+0.020`)** — beating even its disallowed prompting baselines on both `ja` (`0.961` vs `0.927`) and `ru` (`0.989` vs `0.960`, `LFS 0.986 > 0.889`).
- **HIGH vs LOW source pool means (`k=70` `v3+` LSS):**
  - `Llama-3.1-8B-Instruct`: `de` (`0.987` HIGH vs `0.969` LOW), `ja` (`0.947` vs `0.930`), `ru` (`0.972` vs `0.965`).
  - `tiny-aya-global`: `de` (`0.970` vs `0.981`), `ja` (`0.968` vs `0.954`), `ru` (`0.988` vs `0.989`).
- **Previous `v1` bottlenecks resolved (`0` prompt leaks across `7,980` items):**
  - Llama Thai (`th`) sources recovered from `0.062 / 0.549 / 0.100` (`v1`) to **`0.843 / 0.877 / 0.890`** (`v3+`).
  - Tiny Aya `zh_to_de` rose from `0.414 → 0.922`, `th_to_de` from `0.620 → 0.915`, `hi_to_ru` from `0.643 → 0.974`, and `th_to_ru` from `0.650 → 0.944`.

---

## 5. Result Files
- **Final `v3+` (`k=70`) Master Summary & Per-Pair Breakdown:** [results/t3/t3_final_scores_v3.md](results/t3/t3_final_scores_v3.md) · (`v1` master: [results/t3/resultoft3.md](results/t3/resultoft3.md))
- **Llama-3.1-8B-Instruct:** [Baselines (`k=10`)](results/t3/Llama-3.1-8B-Instruct/01_baseline_prompting_english_k10_judged.md) · [Steering v1 (`k=10`)](results/t3/Llama-3.1-8B-Instruct/02_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k10_judged.md) · [Steering v1 (`k=70`)](results/t3/Llama-3.1-8B-Instruct/03_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k70_complete_judged.md) · **[Steering v3+ (`k=70` Best, `0.962` avg)](results/t3/Llama-3.1-8B-Instruct/04_steering_v3_plus_sib_k70_complete_judged.md)**
- **CohereLabs/tiny-aya-global:** [Baselines (`k=10`)](results/t3/tiny-aya-global/01_baseline_prompting_english_k10_judged.md) · [Steering v1 (`k=10`)](results/t3/tiny-aya-global/02_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k10_judged.md) · [Steering v1 (`k=70`)](results/t3/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k70_complete_judged.md) · **[Steering v3+ (`k=70` Best, `0.975` avg)](results/t3/tiny-aya-global/04_steering_v3_plus_sib_k70_complete_judged.md)**
- Full log across all tracks: [EXPERIMENTS.md](EXPERIMENTS.md)
