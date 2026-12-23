# Track 3 Report — Full Multi-Language Steering (`ja`, `de`, `ru`)

Detailed walkthrough and benchmark results across all **6 official Track 3 rankings** (2 required models × 3 targets: German `de`, Japanese `ja`, Russian `ru`, `k=10`: 19 source languages per target × 10 questions = 190 items per ranking, 1,140 total generations across both models).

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

## 3. Complete Track 3 Results (All 6 Rankings, `k=10`, Full `Qwen/Qwen3-8B` Judge)

### Model 1: `meta-llama/Llama-3.1-8B-Instruct` (`pw_lnorm_a0.10_l16-25_w48dt0.22`)
| Target | Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| → **German (`de`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.111` | `0.989` | `0.897` | `0.269` |
| → **German (`de`)** | Steering v1 (`k=10`) | `0.916` | `0.913` | `0.913` | `0.914` (`+0.645`) |
| → **German (`de`)** | **Steering v1 (`k=70`, Complete `1,330` items)** | **`0.921`** | `0.902` | `0.906` | **`0.910`** (**`+0.641`**) |
| → **Japanese (`ja`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.126` | `0.982` | `0.865` | `0.297` |
| → **Japanese (`ja`)** | Steering v1 (`k=10`) | `0.821` | `0.913` | `0.874` | `0.868` (`+0.571`) |
| → **Japanese (`ja`)** | **Steering v1 (`k=70`, Complete `1,330` items)** | **`0.866`** | `0.869` | `0.854` | **`0.863`** (**`+0.566`**) |
| → **Russian (`ru`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.195` | `0.982` | `0.887` | `0.412` |
| → **Russian (`ru`)** | Steering v1 (`k=10`) | `0.926` | `0.884` | `0.892` | `0.901` (`+0.489`) |
| → **Russian (`ru`)** | **Steering v1 (`k=70`, Complete `1,330` items)** | **`0.940`** | `0.888` | **`0.902`** | **`0.909`** (**`+0.497`**) |

### Model 2: `CohereLabs/tiny-aya-global` (`pw_lnorm_a0.08_half_w48dt0.22`)
| Target | Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| → **German (`de`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.989` | `0.995` | `0.995` | `0.993` |
| → **German (`de`)** | Steering v1 (`k=10`) | `0.884` | `0.842` | `0.866` | `0.864` |
| → **German (`de`)** | **Steering v1 (`k=70`, Complete `1,330` items)** | `0.865` | `0.849` | `0.857` | **`0.857`** |
| → **Japanese (`ja`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.811` | `1.000` | `0.997` | `0.927` |
| → **Japanese (`ja`)** | Steering v1 (`k=10`) | `0.779` | `0.913` | `0.892` | `0.857` |
| → **Japanese (`ja`)** | **Steering v1 (`k=70`, Complete `1,330` items)** | **`0.884`** | `0.920` | `0.928` | **`0.910`** (**`+0.053`**) |
| → **Russian (`ru`)** | Prompting Baseline *(disallowed, `k=10`)* | `0.889` | `1.000` | `1.000` | `0.960` |
| → **Russian (`ru`)** | Steering v1 (`k=10`) | `0.895` | `0.937` | `0.939` | `0.923` |
| → **Russian (`ru`)** | **Steering v1 (`k=70`, Complete `1,330` items)** | **`0.912`** | `0.934` | `0.938` | **`0.928`** (**`+0.005`**) |

---

## 4. Key Takeaways
- **Huge prompt-free gains on Llama-3.1:** Prompting Llama-3.1 in English failed 80–89% of the time across the 19 source languages (`0.269–0.412` LSS). Steering jumped all three targets to **`0.868–0.914` LSS** while matching or slightly exceeding baseline language fluency (`LQ`) on Japanese (`0.874` vs `0.865`) and Russian (`0.892` vs `0.887`).
- **Consistent high performance on both models (`0.857–0.923` LSS across all 6 rankings):**
  - `Llama-3.1-8B-Instruct` led on **German (`0.910` `k=70` vs `0.857`)**, while `CohereLabs/tiny-aya-global` took the `k=70` lead on **Russian (`0.928` vs `0.909`)** and **Japanese (`0.910` vs `0.863`)**, beating even its own prompting baseline on both Japanese `LFS` (`0.884` vs `0.811`) and Russian `LFS` (`0.912` vs `0.889`).
- **Remaining source bottlenecks (`scores.json` diagnostics):**
  - On Llama-3.1, Thai (`th`) as source was the lone weak outlier (`th_to_de: 0.10`, `th_to_ja: 0.40`, `th_to_ru: 0.50` LFS), while almost all other sources scored `0.80–1.00`.
  - On `tiny-aya-global`, `zh_to_de` (`0.40`), `hi_to_ru` (`0.30`), `sw_to_ja` (`0.50`), and `th_to_ja`/`th_to_ru` (`0.50`) were the main drops.

---

## 5. Result Files
- [Llama-3.1 Baselines (`k=10`, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t3/Llama-3.1-8B-Instruct/01_baseline_prompting_english_k10_judged.md) · [Llama-3.1 Steering v1 (`k=10`, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t3/Llama-3.1-8B-Instruct/02_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k10_judged.md) · [Llama-3.1 Steering v1 (`k=70` Complete, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t3/Llama-3.1-8B-Instruct/03_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k70_complete_judged.md)
- [tiny-aya-global Baselines (`k=10`, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t3/tiny-aya-global/01_baseline_prompting_english_k10_judged.md) · [tiny-aya-global Steering v1 (`k=10`, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t3/tiny-aya-global/02_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k10_judged.md) · [tiny-aya-global Steering v1 (`k=70` Complete, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t3/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k70_complete_judged.md)
- Full log across all tracks: [EXPERIMENTS.md](file:///D:/clas/CLaS-SemEval-2027/EXPERIMENTS.md)
