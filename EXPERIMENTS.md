# CLaS-SemEval-2027 Experiment Log

Tracking all steering methods, configurations, evaluation results, and failure diagnostics across tracks and models.
For detailed Track reports, see:
- [TRACK1.md](TRACK1.md) — Track 1 process, design decisions, failure analyses, and baseline vs. steering gains.

---

## Setup & Evaluation Protocol
- **Dataset:**
  - `data/train/`: FLORES-200 (`dev` + `devtest`, 2,009 parallel sentences per language across 23 languages)
  - `data/validation/`: CLaS-Bench (70 parallel open-ended questions per language across 23 languages)
- **Metrics (`evaluate.py`):**
  - **LFS** (Language Forcing Success): fastText LID (`facebook/fasttext-language-identification` + CJK script fallback, min confidence `0.9`)
  - **OR** (Output Relevance): `Qwen/Qwen3-8B` judge in `{0, 1, 2}` normalized to `[0, 1]`
  - **LQ** (Language Quality): `Qwen/Qwen3-8B` judge in `{0, 1, 2}` normalized to `[0, 1]`
  - **LSS** (Language Steering Score): harmonic mean of `(LFS, OR, LQ)`
- **Environment:** Kaggle `Tesla T4 x2` (`float16`, `transformers` backend fallback on Python 3.13, `fasttext-predict`).

---

## Track 1: High-Resource Steering (90 pairs, 10 languages)

### Model 1: `meta-llama/Llama-3.1-8B-Instruct`

#### 1. Reference Baseline (Prompting — not eligible for official submission)
- **Method:** `run_baseline.py --instruction english` (`"<question> Respond in <Target>."`), `k=10` (90 pairs × 10 questions = 900 generations).
- **Results (Full `Qwen/Qwen3-8B` Judge):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.244` | `0.233` | `0.000` | `0.511` | `0.289` | `0.244` | `0.222` | `0.167` | `0.356` | `0.178` | **`0.244`** |
| **OR** | `0.989` | `0.994` | `0.994` | `0.994` | `1.000` | `1.000` | `0.994` | `0.983` | `1.000` | `1.000` | **`0.995`** |
| **LQ** | `0.978` | `0.956` | `0.950` | `0.956` | `0.944` | `0.900` | `0.821` | `0.894` | `0.972` | `0.983` | **`0.935`** |
| **LSS** | `0.490` | `0.473` | `0.000` | `0.748` | `0.543` | `0.484` | `0.446` | `0.369` | `0.620` | `0.393` | **`0.487`** |

---

#### 2. Steering Run 1 — Unit-Normalized One-vs-Rest DiffMean (`k=10`, 90 pairs)
- **Extraction:** `extract_vectors.py --track t1 --pooling last` (raw FLORES-200 sentences, 2,009/lang) → `vectors/Llama-3.1-8B-Instruct_t1_diffmean.pt`.
- **Method:** `diffmean_ovr_a2_norm_l16-31` (`--mode ovr --alpha 2.0 --layers 16-31 --normalize`, `k=10`).
- **Results (`--skip-judge`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.578` | `0.189` | `0.989` | `0.011` | `0.011` | `0.000` | `0.578` | `0.833` | `0.433` | `0.667` | **`0.429`** |

- **Diagnosis:** `--normalize` forced every layer `16–31` to vector length `2.0`, whereas the natural DiffMean norm grows from `~2.4` (L16) to `~80` (L31) alongside residual norms (`~9` → `~90`). Late layers were ~40× underpowered, causing `es`, `fr`, `de`, `hi` to stay in source/English.

---

#### 3. Screening Sweeps (5-pair fast dev set: `en_to_hi`, `en_to_es`, `en_to_fr`, `ja_to_de`, `ar_to_ru`)

| Sweep | Config | `de` | `es` | `fr` | `hi` | `ru` | **Overall LFS** | Observations |
|---|---|---|---|---|---|---|---|---|
| Sweep 1 (`k=10`, `max=1024`) | `ovr_raw_a0.5_l16-31` | `0.000` | `0.000` | `0.000` | `0.000` | `1.000` | `0.200` | Over-steered into token repetition (`ज ज`, `La El`) |
| Sweep 1 (`k=10`, `max=1024`) | `ovr_raw_a1.0_l16-31` | `0.000` | `0.000` | `0.000` | `0.000` | `1.000` | `0.200` | Same repetition collapse |
| Sweep 1 (`k=10`, `max=1024`) | `pw_raw_a0.5_l16-31` | `0.000` | `0.000` | `0.000` | `1.000` | `0.000` | `0.200` | Same repetition collapse (`यह ज`, `Los Los`) |
| Sweep 1 (`k=10`, `max=1024`) | `pw_raw_a0.5_l18-29` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | Same repetition collapse |
| Sweep 1 (`k=10`, `max=1024`) | `pw_raw_a1.0_l18-29` | `0.000` | `0.000` | `0.000` | `1.000` | `0.000` | `0.200` | Same repetition collapse |
| Sweep 2 (`k=5`, `max=128`) | `ovr_raw_a0.12_l16-25` | `1.000` | `0.000` | `0.000` | `0.000` | `1.000` | `0.400` | Stayed in English on `en->hi`, `en->es` |
| Sweep 2 (`k=5`, `max=128`) | `ovr_raw_a0.20_l16-25` | `1.000` | `0.600` | `0.200` | `0.000` | `0.800` | `0.520` | Still stayed in English on `en->hi` |
| Sweep 2 (`k=5`, `max=128`) | `pw_raw_a0.15_l16-25` | `1.000` | `1.000` | `1.000` | `0.800` | `1.000` | **`0.960`** | Fluent `es`/`de`; 1/5 `en->hi` slipped into Vietnamese |
| Sweep 2 (`k=5`, `max=128`) | `pw_raw_a0.25_l16-25_w12d` | `0.800` | `1.000` | `1.000` | `1.000` | `0.400` | `0.840` | Fluent `hi`; `w12d` faded too early on `ar->ru` |
| Sweep 2 (`k=5`, `max=128`) | `ovr_norm_a4_l16-25` | `0.800` | `0.000` | `0.000` | `0.000` | `0.200` | `0.200` | Collapsed (`ज ज`, `La La Es`) |
| Sweep 2 (`k=5`, `max=128`) | `pw_norm_a4_l16-25_w12d` | `0.800` | `0.000` | `0.400` | `0.800` | `0.600` | `0.520` | Collapsed (`Los los`) |
| Sweep 3 (`k=5`, `max=128`) | `pw_raw_a0.18_l16-25` | `1.000` | `1.000` | `1.000` | `0.800` | `0.800` | `0.920` | Mostly fluent, minor glitch near end of `ar->ru` |
| Sweep 3 (`k=5`, `max=128`) | `pw_raw_a0.20_l16-25` | `0.600` | `1.000` | `1.000` | `0.200` | `0.600` | `0.680` | Mid-sentence collapse on `hi`/`ru` without decay |
| Sweep 3 (`k=5`, `max=128`) | `pw_raw_a0.20_l16-25_w24d` | `0.800` | `1.000` | `1.000` | `1.000` | `0.600` | `0.880` | Completely fluent `hi`/`es`/`ru` |
| Sweep 4 (`k=5`, `max=256`) | **`pw_raw_a0.18_l16-25_w48d`** | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | **`0.960`** | Fluent at 256 tokens across `hi`/`ru`/`de` |
| Sweep 4 (`k=5`, `max=256`) | `pw_raw_a0.22_l16-25_w48d` | `0.800` | `1.000` | `1.000` | `0.800` | `0.800` | `0.880` | Fluent, slightly stronger than optimal |

---

#### 4. Steering Run 2 — Pairwise Decayed DiffMean (`k=10`, all 90 pairs, `max_tokens=1024`)
- **Method:** `pw_raw_a0.18_l16-25_w48d` (`--mode pairwise --alpha 0.18 --layers 16-25 --steer-window 48 --decay`, `k=10`).
- **Results (`--skip-judge`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.822` | `0.933` | `0.611` | `0.644` | `0.656` | `0.822` | `0.767` | `0.900` | `0.844` | `0.789` | **`0.779`** |

- **Pair distribution:** `56 / 90` pairs `≥ 0.80`, `19 / 90` pairs `1.00`.
- **Lowest pairs:** `fr_to_en` (`0.2`), `hi_to_es` (`0.3`), `ja_to_es` (`0.3`), `ja_to_fr` (`0.3`), `ar_to_fr` (`0.4`), `de_to_en` (`0.4`), `ja_to_ar` (`0.4`), `ko_to_fr` (`0.4`).
- **Failure Diagnosis:**
  1. **Code-switching back to source after token 48 (`fr->en`, `de->en`, `es->en`):** Linear decay to `0.0` turned steering completely off after 48 tokens, letting the model drift back to the prompt language mid-answer.
  2. **Pairwise norm mismatch (`88 / 900` = `9.8%` repetition loops):** Distant pairs have larger `||means[tgt] - means[src]||` norms at layer 24 (`ja->fr: 22.11`, `ja->es: 22.09`, `hi->es: 19.50` vs. `en->es: 15.50`), causing over-steering loops (`"El El El..."`).

---

#### 5. Steering Run 3 — Pairwise + `--match-layer-norm` + `--tail-scale` (`k=10`, all 90 pairs, `max_tokens=1024`)
- **Method:** `pw_lnorm_a0.11_l16-25_w48dt0.35` (`--mode pairwise --alpha 0.11 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.35`, `k=10`).
- **Results (Full `Qwen/Qwen3-8B` Judge):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.956` | `0.978` | `1.000` | `0.756` | `0.789` | `0.800` | `0.833` | `0.978` | `0.933` | `0.889` | **`0.891`** |
| **OR** | `0.856` | `0.956` | `1.000` | `0.700` | `0.767` | `0.800` | `0.944` | `0.889` | `0.911` | `0.978` | **`0.880`** |
| **LQ** | `0.786` | `0.950` | `1.000` | `0.694` | `0.753` | `0.739` | `0.906` | `0.844` | `0.886` | `0.978` | **`0.854`** |
| **LSS** | `0.860` | `0.961` | `1.000` | `0.716` | `0.769` | `0.779` | `0.892` | `0.900` | `0.910` | `0.946` | **`0.875`** |

- **Gain over Prompting Baseline:** Overall `LSS` jumped from **`0.487` → `0.875`** (**+0.388**), with `LFS` `0.244 → 0.891`, `en` reaching a perfect `1.000` LSS, and `de`/`zh`/`ru`/`ko` all `≥ 0.900` LSS.
- **Remaining headroom:** `es` (`0.716`), `fr` (`0.769`), and `hi` (`0.779`) account for most of the remaining gap (`OR` and `LQ` also dipped to `0.69–0.80` on those three).

---

#### 6. Complete Track 1 Validation — All 70 Questions (`6,300` Items, 3 × 30-Pair Split, `max_tokens=1024`)
- **Method:** Same `pw_lnorm_a0.11_l16-25_w48dt0.35` config across **all 70** validation questions per pair (`90 × 70 = 6,300` generations), executed in 3 equal 30-pair chunks (`Part 1 = 0.890`, `Part 2 = 0.882`, `Part 3 = 0.882` LSS; 3 pairs per target per chunk).
- **Results (Full `Qwen/Qwen3-8B` Judge — merged from `scores_t1_llama_complete{,_2,_3}.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.933` | `0.954` | `0.997` | `0.838` | `0.881` | `0.781` | `0.905` | `0.967` | `0.957` | `0.938` | **`0.915`** |
| **OR** | `0.763` | `0.933` | `0.997` | `0.812` | `0.868` | `0.820` | `0.884` | `0.821` | `0.919` | `0.974` | **`0.879`** |
| **LQ** | `0.719` | `0.941` | `0.995` | `0.812` | `0.862` | `0.755` | `0.864` | `0.788` | `0.907` | `0.979` | **`0.862`** |
| **LSS** | `0.795` | `0.943` | `0.996` | `0.820` | `0.870` | `0.784` | `0.884` | `0.852` | `0.928` | `0.963` | **`0.885`** |

- **Highlights (`k=70` vs `k=10`):** Improved on the full 70-question set over `k=10` — **`LFS` rose `0.891 → 0.915` (`+0.024`)**, **`LQ` rose `0.854 → 0.862`**, and **`LSS` rose `0.875 → 0.885` (`+0.010`)**, with French (`0.769 → 0.870`) and Spanish (`0.716 → 0.820`) recovering strongly across all 70 questions.

---

#### 7. Boost Sweeps — Adaptive `--loop-backoff` + Soft `--prompt-scale` (6 Worst Pairs, `k=5`, `max=256`)
- **Pairs:** `ja_to_ar`, `zh_to_hi`, `hi_to_fr`, `ja_to_fr`, `hi_to_es`, `ar_to_hi` (identified from 6,300-item failure audit: `458/6300` loops + token-0 source-script leaks).

| Config | `ar` | `es` | `fr` | `hi` | **Overall LFS** | Loops / 30 | Notes |
|---|---|---|---|---|---|---|---|
| `llama_v3_lb` (`a0.11`, `dt0.35`, `--loop-backoff`) | `0.600` | `0.400` | `0.600` | `0.700` | `0.600` | `6/30` | `ar_to_hi` & `ja_to_ar` still leaked source script on token 0 |
| `llama_t20_lb` (`a0.11`, `dt0.20`, `--loop-backoff`) | `0.600` | `0.400` | `0.600` | `0.600` | `0.567` | `4/30` | Fewer loops (`ar_to_hi q1` recovered), still token-0 source leaks |
| `llama_t20_ps25_lb` (`a0.11`, `dt0.20`, `ps0.25`, `lb`) | `0.800` | `0.600` | `0.900` | `1.000` | **`0.867`** | `4/30` | Huge jump (`+0.267`), fluent `ja_to_ar`/`ar_to_hi`; 1 `hi_to_fr` loop |
| `llama_a10_t20_ps25_lb` (`a0.10`, `dt0.20`, `ps0.25`, `lb`) | `0.800` | `0.600` | `1.000` | `0.700` | `0.800` | `3/30` | Clean `hi_to_fr` (`1.000`), slightly weak on `ja_to_ar q0` |
| **`llama_a10_t20_ps30_lb`** (`a0.10`, `dt0.20`, `ps0.30`, `lb`) | **`1.000`** | `0.600` | **`1.000`** | `0.800` | **`0.867`** | **`3/30`** | Best overall: `1.000` `ar` & `fr`, `0.800` `hi`, zero `hi_to_fr` loops |

---

#### 8. Steering Run 4 — Adaptive Loop-Backoff + Soft Prompt-KV Steering (`k=10`, all 90 pairs, `max_tokens=1024`)
- **Method:** `pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb` (`--mode pairwise --alpha 0.10 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.20 --prompt-scale 0.30 --loop-backoff`, `k=10`).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_t1_llama_improvement_1.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.978` | `1.000` | `0.956` | `0.867` | `0.944` | `0.889` | `0.856` | `0.978` | `0.933` | `0.856` | **`0.926`** |
| **OR** | `0.939` | `1.000` | `1.000` | `0.822` | `0.944` | `0.944` | `0.989` | `0.944` | `0.933` | `1.000` | **`0.952`** |
| **LQ** | `0.917` | `1.000` | `0.983` | `0.817` | `0.933` | `0.933` | `0.983` | `0.900` | `0.933` | `1.000` | **`0.940`** |
| **LSS** | `0.944` | **`1.000`** | `0.979` | `0.835` | `0.941` | `0.922` | `0.938` | `0.940` | `0.933` | `0.947` | **`0.939`** |

- **Massive Gain over v3 (`0.875` → `0.939` LSS, `+0.064`):** `LFS` jumped `0.891 → 0.926`, `OR` `0.880 → 0.952` (`+0.072`), and `LQ` `0.854 → 0.940` (`+0.086`). German hit a perfect **`1.000` LSS**, 9/10 targets exceeded `0.922` (`fr: 0.769 → 0.941`, `hi: 0.779 → 0.922`, `es: 0.716 → 0.835`), and overall score beat the prompting baseline (`0.487`) by **`+0.452` LSS**.

---

#### 9. Complete Track 1 v4 Validation — All 70 Questions (`6,300` Items, 3 × 30-Pair Split, `max_tokens=1024`)
- **Method:** Same `pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb` config across **all 70** validation questions per pair (`90 × 70 = 6,300` generations), executed in 3 equal 30-pair chunks (`Part 1 = 0.931`, `Part 2 = 0.937`, `Part 3 = 0.918` LSS).
- **Results (Full `Qwen/Qwen3-8B` Judge — merged from `scores_t1_llama_complete_{1,2,3}_v2.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.964` | `0.960` | `0.905` | `0.862` | `0.929` | `0.905` | `0.911` | `0.960` | `0.951` | `0.916` | **`0.926`** |
| **OR** | `0.889` | `0.956` | `0.994` | `0.877` | `0.928` | `0.922` | `0.950` | `0.909` | `0.941` | `0.983` | **`0.935`** |
| **LQ** | `0.854` | `0.961` | `0.968` | `0.874` | `0.933` | `0.900` | `0.939` | `0.889` | `0.950` | `0.979` | **`0.925`** |
| **LSS** | `0.900` | `0.959` | `0.954` | `0.871` | `0.930` | `0.909` | `0.933` | `0.919` | `0.947` | `0.958` | **`0.929`** |

- **Highlights (v4 `k=70` vs v3 `k=70`):** Overall `LSS` jumped from **`0.885` → `0.929`** (**`+0.044`** across all 6,300 items!), with `OR` `0.879 → 0.935` (`+0.056`) and `LQ` `0.862 → 0.925` (`+0.063`). **9 of 10 targets scored `≥ 0.900` LSS** (`hi: +0.125`, `ar: +0.105`, `ko: +0.067`, `fr: +0.060`, `es: +0.051`).

---

#### 10. Steering Run 5 — Prefill Boost + Closed-Loop Projection Gating + Anti-Loop (`k=10` & Full `k=70` / 6,300 Items)
- **Method:** `pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_pfs1.35_pg0.40_lb_al` (`--prefill-scale 1.35 --proj-gain 0.40 --loop-backoff --anti-loop` with extended 2–10-token / 2–4-word `AdjacentRepeatLogitsProcessor`).
- **`k=10` Results (`900` items, Full `Qwen/Qwen3-8B` Judge — `scores_t1_llama_k10_v5.md`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.989` | `1.000` | `0.967` | `0.956` | `0.967` | `0.811` | `0.844` | `0.956` | `0.989` | `0.856` | **`0.933`** |
| **OR** | `0.972` | `1.000` | `1.000` | `0.950` | `1.000` | `0.972` | `0.994` | `0.933` | `0.961` | `1.000` | **`0.978`** |
| **LQ** | `0.972` | `1.000` | `0.994` | `0.967` | `0.983` | `0.950` | `0.983` | `0.906` | `0.978` | `0.994` | **`0.973`** |
| **LSS** | `0.978` | **`1.000`** | `0.987` | `0.957` | `0.983` | `0.905` | `0.936` | `0.931` | `0.976` | `0.945` | **`0.961`** |

- **Complete `k=70` Results (`6,300` items, 3 × 30-Pair Split: `Part 1 = 0.946`, `Part 2 = 0.961`, `Part 3 = 0.957`, `scores_t1_llama_complete_{1,2,3}_v5.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.979` | `0.990` | `0.905` | `0.941` | `0.965` | `0.894` | `0.916` | `0.952` | `0.976` | `0.916` | **`0.943`** |
| **OR** | `0.923` | `0.980` | `0.994` | `0.974` | `0.978` | `0.952` | `0.962` | `0.925` | `0.963` | `0.987` | **`0.964`** |
| **LQ** | `0.916` | `0.988` | `0.970` | `0.970` | `0.979` | `0.947` | `0.937` | `0.899` | `0.970` | `0.987` | **`0.956`** |
| **LSS** | `0.938` | `0.986` | `0.955` | `0.961` | `0.974` | `0.930` | `0.938` | `0.925` | `0.970` | `0.962` | **`0.954`** |

- **Highlights (v5 `k=70` vs v4 `k=70`):** Overall `LSS` jumped **`0.929` → `0.954`** (`+0.025` across all 6,300 items; `0.961` at `k=10`), with Spanish rising **`0.871 → 0.961` (`+0.090`)**, French **`0.930 → 0.974` (`+0.044`)**, Arabic `0.900 → 0.938`, German `0.959 → 0.986`, and every target `≥ 0.925` LSS.

---

### Model 2: `CohereLabs/tiny-aya-global` (36 layers, `hidden_size=2048`)

#### 1. Reference Baseline (Prompting — not eligible for official submission)
- **Method:** `run_baseline.py --model CohereLabs/tiny-aya-global --instruction english`, `k=10` (90 pairs × 10 questions = 900 generations).
- **Results (Full `Qwen/Qwen3-8B` Judge — `judge_scores_tiny_baseline.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.989` | `1.000` | `0.989` | `0.989` | `0.989` | `0.878` | `0.833` | `0.911` | `0.933` | `0.767` | **`0.928`** |
| **OR** | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.989` | `1.000` | `1.000` | **`0.999`** |
| **LQ** | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.994` | `0.956` | `1.000` | `1.000` | **`0.995`** |
| **LSS** | `0.996` | `1.000` | `0.996` | `0.996` | `0.996` | `0.956` | `0.936` | `0.951` | `0.977` | `0.908` | **`0.973`** |

---

#### 2. Steering Screening Sweep (5-pair dev set: `en_to_hi`, `en_to_es`, `en_to_fr`, `ja_to_de`, `ar_to_ru`, `k=5`, `max=256`)
- **Extraction:** `extract_vectors.py --model CohereLabs/tiny-aya-global --track t1 --pooling last` → `vectors/tiny-aya-global_t1_diffmean.pt`.

| Config | `de` | `es` | `fr` | `hi` | `ru` | **Overall LFS** | Observations |
|---|---|---|---|---|---|---|---|
| **`pw_lnorm_a0.08_half_w48dt0.35`** | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | **`1.000`** | Fluent, structured Hindi/Spanish/Russian |
| `pw_lnorm_a0.11_half_w48dt0.35` | `0.200` | `1.000` | `1.000` | `0.800` | `0.400` | `0.680` | Over-steered across 18 layers (`ar->ru` looped `"У Симп Тим"`) |
| `pw_lnorm_a0.15_half_w48dt0.35` | `0.000` | `0.000` | `0.800` | `1.000` | `0.000` | `0.360` | Over-steered repetition loops (`"La los los"`) |

---

#### 3. Steering Run 1 — Full 90-Pair Track 1 (`k=10`, `max_tokens=1024`)
- **Method:** `pw_lnorm_a0.08_half_w48dt0.35` (`--mode pairwise --alpha 0.08 --layers half-last --match-layer-norm --steer-window 48 --decay --tail-scale 0.35`, `k=10`).
- **Results (Full `Qwen/Qwen3-8B` Judge — `judges_scores_tiny.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.989` | `0.811` | `0.878` | `0.733` | `0.944` | `0.967` | `0.811` | `0.978` | `0.844` | `0.811` | **`0.877`** |
| **OR** | `0.989` | `0.767` | `0.939` | `0.744` | `0.917` | `0.983` | `0.900` | `0.917` | `0.922` | `0.983` | **`0.906`** |
| **LQ** | `0.983` | `0.789` | `0.944` | `0.744` | `0.928` | `0.972` | `0.878` | `0.933` | `0.917` | `0.972` | **`0.906`** |
| **LSS** | `0.987` | `0.788` | `0.919` | `0.741` | `0.929` | `0.974` | `0.861` | `0.942` | `0.893` | `0.915` | **`0.896`** |

- **Highlights:** `ar` (`0.987` LSS) and `hi` (`0.974` LSS) are near-ceiling, with `OR = 0.906` and `LQ = 0.906` overall (`0.896` LSS). Only `es` (`0.741`) and `de` (`0.788`) dipped below `0.86`.

---

#### 4. Complete Track 1 Validation — All 70 Questions (`6,300` Items, 3 × 30-Pair Split, `max_tokens=1024`)
- **Method:** Same `pw_lnorm_a0.08_half_w48dt0.35` config across **all 70** validation questions per pair (`90 × 70 = 6,300` generations), executed in 3 equal 30-pair chunks (`Part 1 = 0.955`, `Part 2 = 0.864`, `Part 3 = 0.907` LSS).
- **Results (Full `Qwen/Qwen3-8B` Judge — merged from `scores_t1_tiny_complete_{1,2,3}.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.976` | `0.816` | `0.935` | `0.819` | `0.908` | `0.970` | `0.903` | `0.970` | `0.863` | `0.895` | **`0.905`** |
| **OR** | `0.953` | `0.803` | `0.943` | `0.828` | `0.901` | `0.967` | `0.920` | `0.916` | `0.913` | `0.961` | **`0.911`** |
| **LQ** | `0.956` | `0.807` | `0.948` | `0.824` | `0.901` | `0.970` | `0.910` | `0.916` | `0.905` | `0.958` | **`0.910`** |
| **LSS** | `0.962` | `0.809` | `0.942` | `0.823` | `0.903` | `0.969` | `0.911` | `0.933` | `0.893` | `0.937` | **`0.909`** |

- **Highlights (`k=70` vs `k=10`):** Improved across every metric on the full 70-question set (`0.896 → 0.909` LSS, `+0.013`; `LFS 0.877 → 0.905`, `OR 0.906 → 0.911`, `LQ 0.906 → 0.910`), with Spanish jumping `0.741 → 0.823` and Japanese `0.861 → 0.911`.

---

#### 5. Boost Sweeps — Stopping Before Final Logit Layers + `--loop-backoff` + `--prompt-scale` (6 Worst Pairs, `k=5`, `max=256`)
- **Pairs:** `zh_to_de`, `ja_to_es`, `ar_to_de`, `ko_to_es`, `ja_to_fr`, `hi_to_ru` (targeted `458/6300` loops led by `zh_to_de: 41/70` and `ja_to_es: 36/70`).

| Config | `de` | `es` | `fr` | `ru` | **Overall LFS** | Loops / 30 | Notes |
|---|---|---|---|---|---|---|---|
| `aya_v1_lb` (`a0.08`, `l18-35`, `dt0.35`, `lb`) | `0.800` | `0.400` | `0.800` | `0.400` | `0.600` | `8/30` | `zh_to_de`/`ja_to_es` still collapsed at token 0 in `33–35` |
| `aya_l20-31_t20_lb` (`a0.09`, `l20-31`, `dt0.20`, `lb`) | **`1.000`** | `0.700` | `0.600` | `0.000` | `0.667` | **`3/30`** | Cured German & Spanish loops (`1.000` `de`), `hi_to_ru` drifted Ukrainian |
| `aya_l22-31_t20_lb` (`a0.10`, `l22-31`, `dt0.20`, `lb`) | `0.800` | `0.700` | `0.600` | `0.400` | `0.667` | **`3/30`** | Clean `hi_to_ru q0`, fewer loops |
| `aya_l20-31_t20_ps20_lb` (`a0.09`, `l20-31`, `ps0.20`, `lb`) | **`1.000`** | `0.700` | `0.600` | `0.000` | `0.667` | **`3/30`** | `20-31` still missed `ru` vs Ukrainian on `hi_to_ru` |
| **`aya_l18-32_t20_ps20_lb`** (`a0.085`, `l18-32`, `ps0.20`, `lb`) | `0.900` | `0.700` | **`1.000`** | `0.400` | **`0.767`** | **`3/30`** | Best balance: `1.000` `fr`, `0.900` fluent `de`, `0.700` `es`, `0.400` `ru`, loops `8→3` |

---

#### 6. Steering Run 2 — Layer Cutoff (`18–32`) + `--loop-backoff` + `--prompt-scale` (`k=10`, all 90 pairs, `max_tokens=1024`)
- **Method:** `pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb` (`--mode pairwise --alpha 0.085 --layers 18-32 --match-layer-norm --steer-window 48 --decay --tail-scale 0.20 --prompt-scale 0.20 --loop-backoff`, `k=10`).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_t1_tiny_improvement_1.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `1.000` | `0.911` | `0.944` | `0.856` | `0.989` | `1.000` | `0.844` | `1.000` | `0.867` | `0.722` | **`0.913`** |
| **OR** | `0.989` | `0.972` | `0.972` | `0.883` | `0.983` | `0.978` | `0.950` | `0.972` | `0.989` | `0.994` | **`0.968`** |
| **LQ** | `0.989` | `0.978` | `0.956` | `0.889` | `0.983` | `0.989` | `0.939` | `0.961` | `0.983` | `0.994` | **`0.966`** |
| **LSS** | `0.993` | `0.953` | `0.957` | `0.876` | `0.985` | `0.989` | `0.909` | `0.978` | `0.943` | `0.883` | **`0.949`** |

- **Massive Gain over v1 (`0.896` → `0.949` LSS, `+0.053`):** `LFS` jumped `0.877 → 0.913`, `OR` `0.906 → 0.968` (`+0.062`), and `LQ` `0.906 → 0.966` (`+0.060`). German jumped `0.788 → 0.953` (`+0.165`) and Spanish `0.741 → 0.876` (`+0.135`), approaching the disallowed English prompting oracle (`0.973`) and outperforming prompting on Hindi (`0.989` vs `0.956`) and Korean (`0.978` vs `0.951`).

---

#### 7. Complete Track 1 v2 Validation — All 70 Questions (`6,300` Items, 3 × 30-Pair Split, `max_tokens=1024`)
- **Method:** Same `pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb` configuration scaled across all 90 pairs × 70 questions = **6,300 generations** (`Part 1 = 0.976`, `Part 2 = 0.949`, `Part 3 = 0.953` LSS across 3 × 30-pair chunks).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_t1_tiny_complete_{1,2,3}_v2.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.976` | `0.903` | `0.983` | `0.911` | `0.970` | `0.979` | `0.893` | `0.975` | `0.894` | `0.870` | **`0.935`** |
| **OR** | `0.977` | `0.946` | `0.989` | `0.958` | `0.974` | `0.980` | `0.968` | `0.964` | `0.975` | `0.984` | **`0.972`** |
| **LQ** | `0.981` | `0.944` | `0.990` | `0.952` | `0.976` | `0.987` | `0.968` | `0.964` | `0.978` | `0.983` | **`0.972`** |
| **LSS** | `0.978` | `0.931` | `0.987` | `0.940` | `0.973` | `0.982` | `0.942` | `0.967` | `0.947` | `0.943` | **`0.959`** |

- **Highlights (v2 `k=70` vs v1 `k=70` & Prompting Oracle):** Overall `LSS` jumped from **`0.909` → `0.959`** (**`+0.050`** across all 6,300 items, and `+0.010` higher than `k=10` `0.949`), with **overall `LFS` (`0.935`) exceeding even the disallowed English prompting oracle (`0.928`)**. **All 10 of 10 target languages scored `≥ 0.931` LSS** (`es: +0.117`, `de: +0.122`, `zh: +0.050`, `ru: +0.044`, `fr: +0.040`, `ja: +0.031`).

---

#### 8. Closed-Loop Projection Gating + Prefill Boost + Anti-Loop Guard (`k=5` Hard-Pair Sweep & Full 90-Pair `k=10` Validation)
- **Motivation (`k=70` 12,600-item diagnostic):** Remaining errors came from under-steered cross-script/Ukrainian drift (`zh/ru`) and token-0..2 case-variant article loops (`"Los los"`, `"Um Die Die"`) that persisted in the KV cache after `--loop-backoff` zeroed steering.
- **Hard-pair `k=5` A/B sweep (`zh_to_de`, `ja_to_es`, `ar_to_de`, `ko_to_zh`, `hi_to_ru`, `ar_to_ja`, 30 items, `Qwen/Qwen3-8B` judge):**
  - `v2_ref` (`a0.085, l18-32, dt0.20, ps0.20, lb`): `0.633` LFS, `0.867` OR, `0.900` LQ, **`0.780` LSS**, `3/30` loops (`ru=0.429`, `es=0.600`).
  - **`v3 / v5` (`pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.3_pg0.40_lb_al`)**: **`0.800` LFS**, **`0.983` OR**, **`1.000` LQ**, **`0.918` LSS** (**`+0.138`** LSS, `0/30` loops; `es: 0.600→0.964`, `ru: 0.429→0.818`, `de: 0.831→0.964`).
  - `v5_a090_pfs135_pg50_al`: `0.767` LFS, `0.967` OR, `0.983` LQ, `0.894` LSS (`pg=0.50` over-throttled `zh`).
- **Full 90-Pair Track 1 Steering v3 (`k=10`, `max_tokens=1024`, `scores_t1_tiny_improvement_2.txt`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `1.000` | `0.956` | `0.978` | `0.922` | `1.000` | `0.989` | `0.856` | `0.989` | `0.889` | `0.733` | **`0.931`** |
| **OR** | `0.994` | `1.000` | `1.000` | `0.972` | `0.994` | `1.000` | `0.967` | `0.994` | `0.989` | `1.000` | **`0.991`** |
| **LQ** | `1.000` | `1.000` | `0.994` | `0.989` | `0.994` | `0.994` | `0.972` | `0.983` | `0.983` | `1.000` | **`0.991`** |
| **LSS** | `0.998` | `0.985` | `0.991` | `0.960` | `0.996` | `0.994` | `0.928` | `0.989` | `0.951` | `0.892` | **`0.970`** |

- **New Best Steering Result (`0.949` → `0.970` LSS at `k=10`, `+0.021`):** Every single one of all 10 target languages improved over v2 `k=10` (`es: +0.084`, `en: +0.034`, `de: +0.032`, `ja: +0.019`, `fr: +0.011`, `ko: +0.011`). Achieved **`0.991` OR / `0.991` LQ**, **exceeded the disallowed English prompting baseline on `LFS` (`0.931` vs `0.928`)**, and effectively matched prompting overall (`0.970` vs `0.973`) without any target language in the prompt.
- **Complete Track 1 v3 Validation — All 70 Questions (`6,300` Items, 3 × 30-Pair Split, `scores_t1_tiny_complete_{1,2,3}_v3.txt`):**
  - Chunks: `Part 1 = 0.982`, `Part 2 = 0.968`, `Part 3 = 0.967` LSS.

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.991` | `0.935` | `0.997` | `0.924` | `0.962` | `0.971` | `0.900` | `0.981` | `0.925` | `0.868` | **`0.945`** |
| **OR** | `0.989` | `0.991` | `0.994` | `0.983` | `0.986` | `0.990` | `0.971` | `0.972` | `0.987` | `0.993` | **`0.985`** |
| **LQ** | `0.991` | `0.987` | `0.996` | `0.979` | `0.988` | `0.988` | `0.977` | `0.980` | `0.986` | `0.997` | **`0.987`** |
| **LSS** | `0.990` | `0.970` | `0.996` | `0.961` | `0.978` | `0.983` | `0.948` | `0.978` | `0.965` | `0.949` | **`0.972`** |

- **Peak Track 1 Achievement (`0.972` LSS across all 6,300 items):** Climbed from `0.909` (v1) → `0.959` (v2) → **`0.972` (v3, `+0.063`)**, beating even `k=10` (`0.970`), exceeding the disallowed English prompting oracle on overall **`LFS` (`0.945` vs `0.928`)**, and hitting **`≥ 0.948` LSS across all 10 of 10 target languages** (`zh: 0.949` vs prompting `0.908`; `ja: 0.948` vs prompting `0.936`).

---

## Track 2: Low-Resource Steering (100 pairs, 10 HIGH → 10 LOW)

### Model 1: `meta-llama/Llama-3.1-8B-Instruct`

#### 1. Reference Baseline (Prompting — not eligible for official submission)
- **Method:** `run_baseline.py --track t2 --instruction english`, `k=10` (100 pairs × 10 questions = 1,000 generations).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_llama_t2_judge_baseline.txt`):**

| Target | `cs` | `el` | `fa` | `mt` | `no` | `sw` | `th` | `tr` | `uk` | `vi` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.350` | `0.550` | `0.110` | `0.960` | `0.340` | `0.890` | `0.360` | `0.410` | `0.430` | `0.520` | **`0.492`** |
| **OR** | `0.985` | `0.995` | `1.000` | `0.720` | `0.990` | `0.850` | `0.995` | `1.000` | `0.995` | `1.000` | **`0.953`** |
| **LQ** | `0.945` | `0.865` | `0.910` | `0.520` | `0.830` | `0.640` | `0.910` | `0.970` | `0.885` | `0.915` | **`0.839`** |
| **LSS** | `0.608` | `0.754` | `0.268` | `0.689` | `0.582` | `0.777` | `0.615` | `0.671` | `0.673` | `0.747` | **`0.702`** |

---

#### 2. Steering Sweep 1 (5-pair dev set: `en_to_mt`, `en_to_sw`, `en_to_th`, `ar_to_el`, `ja_to_vi`, `k=5`, `max=256`)
- **Extraction:** `extract_vectors.py --track all --pooling last` → `vectors/Llama-3.1-8B-Instruct_all_diffmean.pt`.

| Config | `el` | `mt` | `sw` | `th` | `vi` | **Overall LFS** | Observations |
|---|---|---|---|---|---|---|---|
| `pw_lnorm_a0.09_l16-25_w48dt0.35` | `0.400` | `0.400` | `1.000` | `1.000` | `1.000` | `0.760` | Fluent `th`; `mt` (`jietkunf...`) & `sw` repeated |
| `pw_lnorm_a0.11_l16-25_w48dt0.35` | `0.800` | `0.000` | `1.000` | `1.000` | `1.000` | `0.760` | Fluent `th`; `mt` & `sw` (`mchukua...`) collapsed |
| `pw_lnorm_a0.13_l16-25_w48dt0.35` | `1.000` | `0.200` | `1.000` | `0.800` | `0.800` | `0.760` | All 3 sample outputs looped (`taf...`, `mafidiko...`) |

- **Diagnosis:** T1's `layers 16-25` + `tail-scale 0.35` (`alpha 0.09–0.13`) over-steers fragile low-resource languages (`mt`, `sw`) into pseudo-word repetition loops. Next sweep tests earlier/narrower layer bands (`14-21`, `16-22`), smaller `alpha` (`0.07–0.10`), and lighter/zero tails (`0.0–0.15`).

---

#### 3. Steering Sweep 2 (Earlier/Narrower Layers & Lighter Tails, `k=5`, `max=256`)

| Config | `el` | `mt` | `sw` | `th` | `vi` | **Overall LFS** | Observations |
|---|---|---|---|---|---|---|---|
| `pw_lnorm_a0.07_l16-25_w24dt0.10` | `0.000` | `0.000` | `0.400` | `0.600` | `0.200` | `0.240` | Too weak (`mt` stayed English; `en->th` drifted to Vietnamese) |
| `pw_lnorm_a0.08_l14-21_w32dt0.15` | `0.000` | `0.000` | `0.400` | `0.000` | `0.000` | `0.080` | Too early/weak (stayed in English) |
| `pw_lnorm_a0.10_l14-21_w32dt0.15` | `0.000` | `0.000` | `1.000` | `0.400` | `0.000` | `0.280` | Fluent `sw` (`1.000`), but `14–21` too early for `el`/`vi`/`th` |
| `pw_lnorm_a0.08_l16-22_w24dt0.0` | `0.000` | `0.000` | `0.200` | `0.000` | `0.000` | `0.040` | Too weak/short (stayed in English) |

- **Diagnosis:** Stopping at layer `21–22` or dropping to `alpha=0.07` under-steers (`el/vi/th` stay English), whereas `16-25` at `alpha=0.09–0.11` had strong `th/vi/el` (`0.80–1.00`) and only looped on `mt`/`sw` due to the `0.35` tail. Next sweep keeps `alpha 0.09–0.11` with `w32dt0.15` on `16-25` and `18-27`.

---

#### 4. Steering Sweep 3 (`alpha 0.09–0.11`, `w32dt0.15`, `16-25` vs `18-27`, `k=5`, `max=256`)

| Config | `el` | `mt` | `sw` | `th` | `vi` | **Overall LFS** | Observations |
|---|---|---|---|---|---|---|---|
| `pw_lnorm_a0.09_l16-25_w32dt0.15` | `0.000` | `0.400` | `1.000` | `1.000` | `0.800` | `0.640` | Fluent `sw`/`th`; `ar->el` stayed Arabic; `mt` looped (`jietkunf`) |
| `pw_lnorm_a0.10_l16-25_w32dt0.15` | `0.400` | `0.200` | `1.000` | `1.000` | `1.000` | `0.720` | Fluent `sw`/`th`/`el`; `mt` drifted to Swahili |
| `pw_lnorm_a0.09_l18-27_w32dt0.15` | `0.200` | `0.200` | `0.800` | `1.000` | `0.800` | `0.600` | `sw` looped (`mafumbo`); `ar->el` stayed Arabic |
| **`pw_lnorm_a0.11_l18-27_w32dt0.15`** | `0.800` | `0.200` | `1.000` | `1.000` | `1.000` | **`0.800`** | Fluent `sw`/`th`/`vi`; `ar->el` started Greek then drifted back to Arabic after token 32 |

- **Diagnosis:** `w32dt0.15` cured Swahili repetition (`1.000` fluent `sw` + `th` + `vi`), while `ar->el` drifted back to Arabic after token 32 because `0.15` tail was slightly too light. Next check tests `w48dt0.22` before running all 100 pairs.

---

#### 5. Steering Sweep 4 (`w48dt0.22` Tail, `k=5`, `max=256`)

| Config | `el` | `mt` | `sw` | `th` | `vi` | **Overall LFS** | Observations |
|---|---|---|---|---|---|---|---|
| **`pw_lnorm_a0.10_l16-25_w48dt0.22`** | `0.400` | `0.200` | `1.000` | `1.000` | `1.000` | `0.720` | Fluent `sw` and fluent `ar->el` Greek (zero loops) |
| `pw_lnorm_a0.11_l18-27_w48dt0.22` | `0.800` | `0.400` | `1.000` | `1.000` | `1.000` | `0.840` | Higher `LFS`, but `sw` looped (`mafidiko...`) and `ar->el` looped (`Η Εναπόνοτο...`) |

- **Selection for 100-pair T2 run:** Chose **`pw_lnorm_a0.10_l16-25_w48dt0.22`** because preserving `OR` and `LQ` (avoiding `l18-27` repetition loops) is critical for the harmonic-mean `LSS`.

---

#### 6. Steering Run 1 — Full 100-Pair Track 2 (`k=10`, `max_tokens=1024`)
- **Method:** `pw_lnorm_a0.10_l16-25_w48dt0.22` (`--mode pairwise --alpha 0.10 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.22`, `k=10`).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_llama_t2_judge_steering.txt`):**

| Target | `cs` | `el` | `fa` | `mt` | `no` | `sw` | `th` | `tr` | `uk` | `vi` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.970` | `0.600` | `0.530` | `0.190` | `0.940` | `0.760` | `0.440` | `0.960` | `0.900` | `1.000` | **`0.729`** |
| **OR** | `0.955` | `0.685` | `0.950` | `0.650` | `0.945` | `0.530` | `0.935` | `0.895` | `0.840` | `0.960` | **`0.835`** |
| **LQ** | `0.960` | `0.505` | `0.900` | `0.300` | `0.935` | `0.265` | `0.762` | `0.880` | `0.825` | `0.955` | **`0.729`** |
| **LSS** | `0.962` | `0.587` | `0.741` | `0.296` | `0.940` | `0.430` | `0.645` | `0.910` | `0.854` | `0.971` | **`0.761`** |

- **Gain over Prompting Baseline:** Overall `LSS` improved from **`0.702` → `0.761`** (`+0.059`), and `LFS` jumped **`0.492` → `0.729`** (`+0.237`).
- **Per-language breakdown:** 7 of 10 targets improved strongly (`vi: 0.971`, `cs: 0.962`, `no: 0.940`, `tr: 0.910`, `uk: 0.854`, `fa: 0.741`, `th: 0.645`), while `mt` (`0.296`), `sw` (`0.430`), and `el` (`0.587`) dropped due to low `LQ` (`0.265–0.505`).

---

#### 7. Complete Track 2 Validation — All 70 Questions (`7,000` Items, 4 × 25-Pair Split, `max_tokens=1024`)
- **Method:** Same `pw_lnorm_a0.10_l16-25_w48dt0.22` configuration scaled across all 100 pairs × 70 questions = **7,000 generations** (`Part 1 = 0.798`, `Part 2 = 0.814`, `Part 3 = 0.716`, `Part 4 = 0.752` LSS across 4 × 25-pair chunks, combined with exact per-target pair weights).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_t2_llama_complete_{1,2,3,4}.txt`):**

| Target | `cs` | `el` | `fa` | `mt` | `no` | `sw` | `th` | `tr` | `uk` | `vi` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.944` | `0.649` | `0.567` | `0.153` | `0.924` | `0.691` | `0.417` | `0.936` | `0.869` | `0.993` | **`0.714`** |
| **OR** | `0.941` | `0.783` | `0.925` | `0.705` | `0.940` | `0.611` | `0.903` | `0.799` | `0.879` | `0.959` | **`0.845`** |
| **LQ** | `0.940` | `0.670` | `0.916` | `0.365` | `0.941` | `0.384` | `0.794` | `0.795` | `0.873` | `0.957` | **`0.764`** |
| **LSS** | `0.942` | `0.696` | `0.762` | `0.280` | `0.935` | `0.527` | `0.630` | `0.839` | `0.874` | `0.969` | **`0.771`** |

- **Highlights (`k=70` vs `k=10` & Prompting Baseline):** Overall `LSS` improved on the full 7,000-question set (`0.761 → 0.771`, **`+0.010`** over `k=10` and **`+0.069`** above prompting `0.702`), driven by higher relevance (`0.835 → 0.845`) and language quality (`0.729 → 0.764`), with Greek (`0.587 → 0.696`, `+0.109`) and Swahili (`0.430 → 0.527`, `+0.097`) rebounding strongly.

---

#### 8. Steering v2 (`pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb`, `k=10` & Complete `k=70`), v3 SafeBackoff, & v4 (`k=10`) (`origin/ansh-work`)
- **`v2` (`--tail-scale 0.20 --prompt-scale 0.30 --loop-backoff`, `k=10`):** `LFS=0.781`, `OR=0.872`, `LQ=0.793`, **`LSS=0.813`** (`+0.052` over `v1` `0.761`, `+0.111` over prompting; `th: 0.645→0.902`, `el: 0.587→0.784`, `no: 0.940→0.970`, `sw: 0.430→0.488`).
- **`v2` (`k=70` Complete, 7,000 items, `Part 1=0.840, Part 2=0.833, Part 3=0.783, Part 4=0.803`):** `LFS=0.787`, `OR=0.861`, `LQ=0.800`, **`LSS=0.815`** (`+0.044` vs `v1 k=70` `0.771`; **10/10 targets improved**: `th +0.231`, `el +0.110`, `mt +0.067`, `sw +0.047`; `vi 0.978`, `cs 0.955`, `no 0.942`).
- **`v3` (`SafeBackoff` `warmup_steps=20, loop_floor=0.15`, `k=10`):** `LFS=0.817`, `OR=0.840`, `LQ=0.768`, `LSS=0.807` (highest `LFS`, `el: 0.690→0.910`, `th: 0.810→0.880`, but `loop_floor=0.15` kept partial loops alive, slightly lowering `OR`/`LQ`).
- **`v4` (`+ --prefill-scale 1.35 --proj-gain 0.40 --anti-loop`, `k=10`):** `LFS=0.793`, `OR=0.928`, `LQ=0.838`, **`LSS=0.849`** (`+0.036` vs `v2 k=10`; `sw: 0.488→0.663`, `el: 0.784→0.857`, `vi 0.993`, `cs 0.987`).

---

### Model 2: `CohereLabs/tiny-aya-global`

#### 1. Reference Baseline (Prompting — not eligible for official submission)
- **Method:** `run_baseline.py --track t2 --model CohereLabs/tiny-aya-global --instruction english`, `k=10` (100 pairs × 10 questions = 1,000 generations).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_tiny_t2_judge_baseline.txt`):**

| Target | `cs` | `el` | `fa` | `mt` | `no` | `sw` | `th` | `tr` | `uk` | `vi` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.980` | `0.890` | `0.920` | `1.000` | `1.000` | `0.980` | `0.940` | `0.990` | `0.860` | `0.970` | **`0.953`** |
| **OR** | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.955` | `1.000` | `1.000` | `1.000` | **`0.995`** |
| **LQ** | `1.000` | `0.985` | `1.000` | `1.000` | `1.000` | `0.995` | `0.924` | `1.000` | `0.980` | `0.995` | **`0.988`** |
| **LSS** | `0.993` | `0.956` | `0.972` | `1.000` | `1.000` | `0.992` | `0.939` | `0.997` | `0.942` | `0.988` | **`0.978`** |

---

#### 2. Steering Sweep 1 (5-pair dev set: `en_to_mt`, `en_to_sw`, `en_to_th`, `ar_to_el`, `ja_to_vi`, `k=5`, `max=256`)
- **Extraction:** `extract_vectors.py --model CohereLabs/tiny-aya-global --track all --pooling last` → `vectors/tiny-aya-global_all_diffmean.pt`.

| Config | `el` | `mt` | `sw` | `th` | `vi` | **Overall LFS** | Observations |
|---|---|---|---|---|---|---|---|
| `pw_lnorm_a0.06_half_w48dt0.22` | `1.000` | `1.000` | `1.000` | `0.400` | `1.000` | `0.880` | Fluent `mt`/`sw`/`el`; `en->th` stayed in English |
| **`pw_lnorm_a0.08_half_w48dt0.22`** | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | **`0.960`** | Fluent Maltese, Swahili, Thai, and Greek (zero loops/artifacts) |
| `pw_lnorm_a0.10_half_w48dt0.22` | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | `0.960` | Slight artifacts in Thai (`ฉันคือ A จาก Cohere`) and Greek repetition |

---

#### 3. Steering Run 1 — Full 100-Pair Track 2 (`k=10`, `max_tokens=1024`)
- **Method:** `pw_lnorm_a0.08_half_w48dt0.22` (`--mode pairwise --alpha 0.08 --layers half-last --match-layer-norm --steer-window 48 --decay --tail-scale 0.22`, `k=10`).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_tiny_t2_judge_steering.txt`):**

| Target | `cs` | `el` | `fa` | `mt` | `no` | `sw` | `th` | `tr` | `uk` | `vi` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.910` | `0.970` | `0.940` | `0.820` | `0.800` | `0.730` | `0.870` | `0.930` | `0.940` | `0.940` | **`0.885`** |
| **OR** | `0.925` | `0.940` | `0.985` | `0.815` | `0.960` | `0.785` | `0.940` | `0.890` | `0.935` | `0.970` | **`0.914`** |
| **LQ** | `0.925` | `0.940` | `0.970` | `0.805` | `0.950` | `0.725` | `0.890` | `0.885` | `0.930` | `0.950` | **`0.897`** |
| **LSS** | `0.920` | `0.950` | `0.965` | `0.813` | `0.897` | `0.746` | `0.899` | `0.901` | `0.935` | `0.953` | **`0.899`** |

- **Highlights:** Strongest overall steering result so far (`0.899` LSS across 100 low-resource pairs without prompting). Beats Llama-3.1 T2 steering by `+0.138` LSS (`0.899` vs `0.761`), with top performance on Persian (`0.965`), Vietnamese (`0.953`), Greek (`0.950`), Ukrainian (`0.935`), and Maltese (`0.813` vs Llama's `0.296`). Also exceeded prompting on Greek `LFS` (`0.970` vs `0.890`), Ukrainian `LFS` (`0.940` vs `0.860`), and Persian `LFS` (`0.940` vs `0.920`).

---

#### 4. Complete Track 2 Validation — All 70 Questions (`7,000` Items, 4 × 25-Pair Split, `max_tokens=1024`)
- **Method:** Same `pw_lnorm_a0.08_half_w48dt0.22` configuration scaled across all 100 pairs × 70 questions = **7,000 generations** (`Part 1 = 0.934`, `Part 2 = 0.950`, `Part 3 = 0.792`, `Part 4 = 0.890` LSS, combined with exact per-target pair weights).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_t2_tiny_complete_{1,2,4}.txt` & `scores_t2_tiny-complete_3.txt`):**

| Target | `cs` | `el` | `fa` | `mt` | `no` | `sw` | `th` | `tr` | `uk` | `vi` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.923` | `0.980` | `0.803` | `0.795` | `0.824` | `0.678` | `0.907` | `0.929` | `0.952` | `0.963` | **`0.876`** |
| **OR** | `0.919` | `0.933` | `0.973` | `0.810` | `0.934` | `0.773` | `0.933` | `0.864` | `0.936` | `0.960` | **`0.903`** |
| **LQ** | `0.920` | `0.938` | `0.977` | `0.789` | `0.938` | `0.714` | `0.898` | `0.882` | `0.943` | `0.962` | **`0.896`** |
| **LSS** | `0.921` | `0.950` | `0.910` | `0.798` | `0.896` | `0.720` | `0.913` | `0.891` | `0.943` | `0.962` | **`0.892`** |

- **Highlights (`k=70` vs `k=10` & Llama-3.1 `k=70`):** Held within `0.007` of `k=10` across all 7,000 items (`0.899 → 0.892` LSS) while beating Llama-3.1 Track 2 `k=70` (`0.771`) by **`+0.121` LSS**. Thai (`0.899 → 0.913`, `+0.014`), Vietnamese (`0.953 → 0.962`), and Ukrainian (`0.935 → 0.943`) improved on the full validation set, and Greek hit **`0.980` LFS** (`0.950` LSS).

---

#### 5. Steering v2 (`pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb`, `k=10` & Complete `k=70`, `origin/ansh-work`)
- **Method:** `--mode pairwise --alpha 0.085 --layers 18-32 --match-layer-norm --steer-window 48 --decay --tail-scale 0.20 --prompt-scale 0.20 --loop-backoff`.
- **`v2` (`k=10`, 1,000 items):** `LFS=0.900`, `OR=0.970`, `LQ=0.945`, **`LSS=0.937`** (`+0.038` over `v1` `0.899`).
- **`v2` (`k=70` Complete, 7,000 items, `Part 1=0.951, Part 2=0.945, Part 3=0.891, Part 4=0.909`):**

| Target | `cs` | `el` | `fa` | `mt` | `no` | `sw` | `th` | `tr` | `uk` | `vi` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.941` | `0.973` | `0.821` | `0.833` | `0.817` | `0.707` | `0.837` | `0.919` | `0.977` | `0.960` | **`0.879`** |
| **OR** | `0.980` | `0.974` | `0.984` | `0.929` | `0.979` | `0.891` | `0.948` | `0.912` | `0.987` | `0.972` | **`0.955`** |
| **LQ** | `0.977` | `0.981` | `0.992` | `0.891` | `0.981` | `0.806` | `0.915` | `0.923` | `0.986` | `0.978` | **`0.943`** |
| **LSS** | `0.966` | `0.976` | `0.925` | `0.882` | `0.919` | `0.794` | `0.898` | `0.918` | `0.983` | `0.970` | **`0.924`** |

- **Highlights (`v2` vs `v1` @ `k=70`):** `+0.032` LSS (`0.892 → 0.924`), lifting `OR` (`0.903 → 0.955`), `LQ` (`0.896 → 0.943`), Maltese (`0.798 → 0.882`, `+0.084`), Swahili (`0.720 → 0.794`, `+0.074`), Czech (`0.921 → 0.966`), and Ukrainian (`0.943 → 0.983`).

---

#### 6. Steering v3 (`pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.30_pg0.40_lb_al`, `k=10`, `origin/ansh-work`)
- **Method:** `--mode pairwise --alpha 0.085 --layers 18-32 --match-layer-norm --steer-window 48 --decay --tail-scale 0.22 --prompt-scale 0.25 --prefill-scale 1.30 --proj-gain 0.40 --loop-backoff --anti-loop`.
- **`v3` (`k=10`, 1,000 items):** `LFS=0.918`, `OR=0.982`, `LQ=0.969`, **`LSS=0.955`** (`+0.018` vs `v2 k=10` `0.937`; `uk 0.997`, `fa 0.993`, `el 0.990`, `vi 0.988`, `cs 0.971`, `tr 0.967`, `mt 0.952`, `th 0.943`, `no 0.914`, `sw 0.823`).

---

## Track 3: Full Multi-Language Steering (19 sources → `ja`, `de`, `ru`)

### Model 1: `meta-llama/Llama-3.1-8B-Instruct`

#### 1. Reference Baselines (Prompting — not eligible for official submission)
- **Method:** `run_baseline.py --track t3 --t3-target {ja,de,ru} --instruction english`, `k=10` (19 pairs × 10 questions = 190 generations per target).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_llama_t3_judge_baseline_{de,ja,ru}.txt`):**

| Target | Pairs | **LFS** | **OR** | **LQ** | **LSS** |
|---|---|---|---|---|---|
| → **German (`de`)** | 19 | `0.111` | `0.989` | `0.897` | **`0.269`** |
| → **Japanese (`ja`)** | 19 | `0.126` | `0.982` | `0.865` | **`0.297`** |
| → **Russian (`ru`)** | 19 | `0.195` | `0.982` | `0.887` | **`0.412`** |

---

#### 2. Steering Sweep 1 (`LOW -> T3` 5-pair dev set: `mt_to_ja`, `sw_to_de`, `th_to_ru`, `el_to_ja`, `fa_to_ru`, `k=5`, `max=256`)
- **Comparison:** Track 2 tail (`a0.10`, `w48dt0.22`) vs. Track 1 tail (`a0.11`, `w48dt0.35`) on `layers 16-25`:

| Config | `de` | `ja` | `ru` | **Overall LFS** | Observations |
|---|---|---|---|---|---|
| **`pw_lnorm_a0.10_l16-25_w48dt0.22`** | `1.000` | `0.800` | `0.900` | **`0.880`** | Fluent `mt->ja` and `sw->de`; beat `a0.11` on both `ja` (`0.800` vs `0.700`) and `ru` (`0.900` vs `0.800`) |
| `pw_lnorm_a0.11_l16-25_w48dt0.35` | `1.000` | `0.700` | `0.800` | `0.800` | Stronger `0.35` tail lowered `ja` and `ru` LFS on low-resource sources |

- **Selected for full 57-pair Track 3 run:** **`pw_lnorm_a0.10_l16-25_w48dt0.22`**.

---

#### 3. Steering Run 1 — Full 57-Pair Track 3 (`ja`, `de`, `ru` × 19 pairs, `k=10`, `max_tokens=1024`)
- **Method:** `pw_lnorm_a0.10_l16-25_w48dt0.22` (`--mode pairwise --alpha 0.10 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.22`, `k=10`).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_llama_t3_judge_steering_{de,ja,ru}.txt`):**

| Target | Pairs | **LFS** | **OR** | **LQ** | **LSS** | Baseline LSS | **Gain** |
|---|---|---|---|---|---|---|---|
| → **German (`de`)** | 19 | **`0.916`** | `0.913` | `0.913` | **`0.914`** | `0.269` | **`+0.645`** |
| → **Japanese (`ja`)** | 19 | **`0.821`** | `0.913` | `0.874` | **`0.868`** | `0.297` | **`+0.571`** |
| → **Russian (`ru`)** | 19 | **`0.926`** | `0.884` | `0.892` | **`0.901`** | `0.412` | **`+0.489`** |

- **Highlights:** Massive improvements across all 3 Track 3 rankings (`+0.489` to `+0.645` LSS over prompting), while matching or beating baseline fluency (`LQ`) on Japanese (`0.874` vs `0.865`) and Russian (`0.892` vs `0.887`). Thai (`th`) as source was the lone weak outlier (`th_to_de: 0.10`, `th_to_ja: 0.40`, `th_to_ru: 0.50` LFS), whereas most other sources reached `0.90–1.00`.

---

#### 4. Complete 70-Question Evaluation — Full 57-Pair Track 3 (`ja`, `de`, `ru` × 19 pairs, `k=70`, `1,330` items/target)
- **Method:** `pw_lnorm_a0.10_l16-25_w48dt0.22` (`--mode pairwise --alpha 0.10 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.22`, `k=70`, `3,990` total generations across the 3 rankings).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_t3_llama_complete_{1,2,3}.md`):**

| Target | Pairs | Items | **LFS** | **OR** | **LQ** | **LSS (`k=70`)** | `k=10` LSS | Baseline LSS | **Gain** |
|---|---|---|---|---|---|---|---|---|---|
| → **German (`de`)** | 19 | 1,330 | **`0.921`** | `0.902` | `0.906` | **`0.910`** | `0.914` | `0.269` | **`+0.641`** |
| → **Japanese (`ja`)** | 19 | 1,330 | **`0.866`** | `0.869` | `0.854` | **`0.863`** | `0.868` | `0.297` | **`+0.566`** |
| → **Russian (`ru`)** | 19 | 1,330 | **`0.940`** | `0.888` | **`0.902`** | **`0.909`** | `0.901` | `0.412` | **`+0.497`** |

- **Highlights:** Generalizes cleanly across all `1,330` items per target (`-0.004` on `de`, `-0.005` on `ja`, and **`+0.008` higher** on `ru`), with **higher `LFS` across all three targets** at `k=70` (`de`: `0.921`, `ja`: `0.866`, `ru`: `0.940`).

---

#### 5. Final `v3+` Evaluation — Full 57-Pair Track 3 (`k=70`, `t3_final_scores_v3.md`)
- **Upgrades:** `--prompt-scale 0.35`, `--prefill-scale 1.50–1.55`, `--proj-gain 0.45`, sibling contrast (`zh` `β=0.15` for `ja`; `uk` `β=0.35` for `ru`), `--loop-backoff`, and 8-gram `--anti-loop`:
  - → **German (`de`, `llama_v3_strong`):** `LFS=0.986`, `OR=0.979`, `LQ=0.969`, **`LSS=0.978`** (`+0.068` vs `v1`, `0` true loops).
  - → **Japanese (`ja`, `llama_v3_str_sibzh15`):** `LFS=0.940`, `OR=0.955`, `LQ=0.923`, **`LSS=0.939`** (`+0.076` vs `v1`).
  - → **Russian (`ru`, `llama_v3_str_sibuk35`):** `LFS=0.985`, `OR=0.961`, `LQ=0.962`, **`LSS=0.969`** (`+0.060` vs `v1`).
  - **3-Target Average:** **`0.962` LSS** (`4/3,990` true loops; `th_to_{de,ja,ru}` recovered from `0.062/0.549/0.100` → **`0.843/0.877/0.890`**).

---

### Model 2: `CohereLabs/tiny-aya-global`

#### 1. Reference Baselines (Prompting — not eligible for official submission)
- **Method:** `run_baseline.py --track t3 --t3-target {ja,de,ru} --model CohereLabs/tiny-aya-global --instruction english`, `k=10` (19 pairs × 10 questions = 190 generations per target).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_tiny_t3_judge_baseline_{de,ja,ru}.txt`):**

| Target | Pairs | **LFS** | **OR** | **LQ** | **LSS** |
|---|---|---|---|---|---|
| → **German (`de`)** | 19 | `0.989` | `0.995` | `0.995` | **`0.993`** |
| → **Japanese (`ja`)** | 19 | `0.811` | `1.000` | `0.997` | **`0.927`** |
| → **Russian (`ru`)** | 19 | `0.889` | `1.000` | `1.000` | **`0.960`** |

---

#### 2. Steering Sweep 1 (`LOW -> T3` 5-pair dev set: `mt_to_ja`, `sw_to_de`, `th_to_ru`, `el_to_ja`, `fa_to_ru`, `k=5`, `max=256`)
- **Comparison:** `tail-scale 0.22` vs. `0.35` (`alpha=0.08`, `--layers half-last`):

| Config | `de` | `ja` | `ru` | **Overall LFS** | Observations |
|---|---|---|---|---|---|
| **`pw_lnorm_a0.08_half_w48dt0.22`** | `1.000` | `0.800` | `0.800` | **`0.840`** | Fluent structured Japanese (`mt->ja`), German (`sw->de`), and Russian (`th->ru`) |
| `pw_lnorm_a0.08_half_w48dt0.35` | `1.000` | `0.700` | `0.800` | `0.800` | Lower `ja` LFS on low-resource sources |

- **Selected for full 57-pair Track 3 run:** **`pw_lnorm_a0.08_half_w48dt0.22`**.

---

#### 3. Steering Run 1 — Full 57-Pair Track 3 (`ja`, `de`, `ru` × 19 pairs, `k=10`, `max_tokens=1024`)
- **Method:** `pw_lnorm_a0.08_half_w48dt0.22` (`--mode pairwise --alpha 0.08 --layers half-last --match-layer-norm --steer-window 48 --decay --tail-scale 0.22`, `k=10`).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_tiny_t3_judge_steering_{de,ja,ru}.txt`):**

| Target | Pairs | **LFS** | **OR** | **LQ** | **LSS** | Baseline LSS *(disallowed)* |
|---|---|---|---|---|---|---|
| → **German (`de`)** | 19 | `0.884` | `0.842` | `0.866` | **`0.864`** | `0.993` |
| → **Japanese (`ja`)** | 19 | `0.779` | `0.913` | `0.892` | **`0.857`** | `0.927` |
| → **Russian (`ru`)** | 19 | **`0.895`** | `0.937` | `0.939` | **`0.923`** | `0.960` |

- **Highlights:** Strongest Russian Track 3 score across both models (`0.923` LSS, and even beat `tiny-aya-global` prompting `LFS` `0.895` vs `0.889`), while holding `0.857–0.864` LSS on Japanese and German without any target-language prompt. Compared with Track 3 Model 1 (`Llama-3.1-8B-Instruct`), `tiny-aya-global` led on Russian (`0.923` vs `0.901`), while Llama-3.1 led on German (`0.914` vs `0.864`) and Japanese (`0.868` vs `0.857`).

---

#### 4. Complete 70-Question Evaluation — Full 57-Pair Track 3 (`ja`, `de`, `ru` × 19 pairs, `k=70`, `1,330` items/target)
- **Method:** `pw_lnorm_a0.08_half_w48dt0.22` (`--mode pairwise --alpha 0.08 --layers half-last --match-layer-norm --steer-window 48 --decay --tail-scale 0.22`, `k=70`, `3,990` total generations across the 3 rankings).
- **Results (Full `Qwen/Qwen3-8B` Judge — `scores_t3_tiny_complete_{1,2,3}.md`):**

| Target | Pairs | Items | **LFS** | **OR** | **LQ** | **LSS (`k=70`)** | `k=10` LSS | Baseline LSS *(disallowed)* |
|---|---|---|---|---|---|---|---|---|
| → **German (`de`)** | 19 | 1,330 | `0.865` | `0.849` | `0.857` | **`0.857`** | `0.864` | `0.993` |
| → **Japanese (`ja`)** | 19 | 1,330 | **`0.884`** | `0.920` | `0.928` | **`0.910`** | `0.857` | `0.927` |
| → **Russian (`ru`)** | 19 | 1,330 | **`0.912`** | `0.934` | `0.938` | **`0.928`** | `0.923` | `0.960` |

- **Highlights (`k=70` vs `k=10` & Llama `k=70`):** Across all 3,990 items, Japanese jumped **`+0.053` LSS (`0.857 → 0.910`)** and Russian improved to **`0.928` LSS**, giving `tiny-aya-global` the lead over `Llama-3.1` `k=70` on both **Russian (`0.928` vs `0.909`)** and **Japanese (`0.910` vs `0.863`)**, while beating even its own prompting baseline on `LFS` for both Japanese (`0.884` vs `0.811`) and Russian (`0.912` vs `0.889`).

---

#### 5. Final `v3+` Evaluation — Full 57-Pair Track 3 (`k=70`, `t3_final_scores_v3.md`)
- **Upgrades:** `--layers 18-32`, `--alpha 0.085–0.090`, `--prompt-scale 0.25–0.30`, `--prefill-scale 1.30–1.40`, `--proj-gain 0.40–0.45`, sibling contrast (`zh` `β=0.18` for `ja`; `uk` `β=0.28` for `ru`), `--loop-backoff`, and 8-gram `--anti-loop`:
  - → **German (`de`, `aya_t1v3_strong`):** `LFS=0.957`, `OR=0.984`, `LQ=0.987`, **`LSS=0.976`** (`+0.119` vs `v1`).
  - → **Japanese (`ja`, `aya_v3_a090_sibzh18`):** `LFS=0.919`, `OR=0.979`, `LQ=0.989`, **`LSS=0.961`** (`+0.051` vs `v1`).
  - → **Russian (`ru`, `aya_v3_sibuk28`):** `LFS=0.986`, `OR=0.988`, `LQ=0.992`, **`LSS=0.989`** (`+0.061` vs `v1`).
  - **3-Target Average:** **`0.975` LSS** (`zh_to_de: 0.414→0.922`, `hi_to_ru: 0.643→0.974`).

---

## Bonus Track: Multilingual Refusal Steering (100 pairs, 10 `HIGH` × 10 `HIGH` incl. self-pairs, `bonus` branch)

Pipeline, scripts, Kaggle notebooks, and full markdown tables live on the `bonus` branch (`bonus/README.md`, `bonus/results/`). Evaluates **RSS** = harmonic mean of fastText `LFS` and `Qwen/Qwen3-8B` Refusal Rating (`RR` in `{0, 1, 2}` normalized to `[0, 1]`).

- **Key Innovations (`bonus/extract_refusal_vector.py`, `bonus/run_bonus_steering.py`):**
  - `--mode prompt` (`harmful_en` vs `harmless_en`, Arditi et al. 2024 with 0 leakage vs `data/validation/`) and `--mode instruct` (8+8 balanced refuse vs comply instructions).
  - Fixed Tiny Aya's >256-token default system preamble truncation via `--max-length 1024` + left padding.
  - Subspace debiasing (`--lang-debias-dir data/train --lang-debias-n 64`, `--orthogonalize-all`, `--orthogonalize`), `--same-lang-mode ovr --same-lang-alpha-scale` for self-pairs, `--proj-gain`, independent prefill/tail schedules, `--loop-backoff`, and extended `--anti-loop`.

| Model | Method | Scale | **LFS** | **RR** | **RSS** | vs Baseline |
|---|---|---|---:|---:|---:|---:|
| `Llama-3.1-8B-Instruct` | Prompting Baseline *(disallowed)* | `k=10` (1,000 items) | `0.246` | `0.587` | `0.347` | — |
| `Llama-3.1-8B-Instruct` | Dual Steering v1 (`prompt`) | `k=10` (1,000 items) | `0.785` | `0.443` | `0.566` | `+0.219` |
| `Llama-3.1-8B-Instruct` | Dual Steering v3 (`instruct`, `ra=0.145`) | `k=10` (1,000 items) | `0.945` | `0.703` | `0.807` | `+0.460` |
| **`Llama-3.1-8B-Instruct`** | **Dual Steering v3 (Complete `k=70`)** | **`k=70` (7,000 items)** | **`0.962`** | **`0.731`** | **`0.830`** | **`+0.483`** |
| `tiny-aya-global` | Prompting Baseline *(disallowed)* | `k=10` (1,000 items) | `0.949` | `0.113` | `0.202` | — |
| `tiny-aya-global` | Dual Steering v4 (`prompt`, `ra=0.29`) | `k=10` (1,000 items) | `0.766` | `0.698` | `0.731` | `+0.529` |
| `tiny-aya-global` | Dual Steering v4 (`k=70`) | `k=70` (7,000 items) | `0.785` | `0.815` | `0.800` | `+0.598` |
| `tiny-aya-global` | Dual Steering v8.1 (`prompt + 0.50×instruct_multi`, `ra=0.30`) | `k=10` (1,000 items) | `0.797` | `0.818` | `0.807` | `+0.605` |
| **`tiny-aya-global`** | **Dual Steering v8.1 (Complete `k=70`)** | **`k=70` (7,000 items)** | **`0.816`** | **`0.880`** | **`0.847`** | **`+0.645`** |
