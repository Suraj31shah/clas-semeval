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

#### 6. Planned Next Experiments
- **Upcoming:**
  1. Complete Track 1 on **Model 2 (`CohereLabs/tiny-aya-global`)** — full 90 pairs (`alpha=0.08`, `--layers half-last`) + `Qwen3-8B` evaluation.
  2. (Optional T1 boost on Llama-3.1) Test `--chat-template` extraction or orthogonal source projection to lift `es`/`fr`/`hi` above `0.85` LSS.
  3. Move to **Track 2 (100 pairs)**, **Track 3 (`ja`, `de`, `ru`)**, and **Bonus Track (Refusal)**.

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
