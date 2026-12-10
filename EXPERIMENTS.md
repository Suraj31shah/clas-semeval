# CLaS-SemEval-2027 Experiment Log

Tracking all steering methods, configurations, evaluation results, and failure diagnostics across tracks and models.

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
- **Results (`--skip-judge`):**

| Target | `ar` | `de` | `en` | `es` | `fr` | `hi` | `ja` | `ko` | `ru` | `zh` | **Overall** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LFS** | `0.244` | `0.233` | `0.000` | `0.511` | `0.289` | `0.244` | `0.222` | `0.167` | `0.356` | `0.178` | **`0.244`** |

*(OR / LQ / LSS pending full `Qwen3-8B` judge run.)*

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

#### 5. Planned Next Experiments
- **Upgrade implemented in `run_steering.py`:**
  - `--match-layer-norm`: scales each `(src, tgt)` vector at layer $l$ to the average residual norm at layer $l$, making steering strength uniform across all 90 pairs.
  - `--tail-scale`: keeps a gentle steering floor (e.g., `0.35`) after `--steer-window` tokens instead of decaying to `0.0`.
- **Upcoming:**
  1. Test `--match-layer-norm --tail-scale 0.35` (`alpha ≈ 0.11`) on the weak pairs (`fr_to_en hi_to_es ja_to_es ja_to_fr ar_to_ru`), then run all 90 pairs.
  2. Run `Qwen/Qwen3-8B` full judge (`--batch-size 4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) on baseline (`english`) and best steering run(s) to measure `OR`, `LQ`, `LSS`.
  3. Repeat Track 1 on **Model 2 (`CohereLabs/tiny-aya-global`)**.
  4. Move to **Track 2 (100 pairs)**, **Track 3 (`ja`, `de`, `ru`)**, and **Bonus Track (Refusal)**.
