# Track 3 Complete Results (`k=70` Full Validation) — Llama-3.1-8B-Instruct & tiny-aya-global

Structured summary of all **6 official Track 3 rankings** (`2` required models × `3` target languages: German `de`, Japanese `ja`, Russian `ru`) evaluated on the **full `k=70` CLaS-Bench validation set** (`19` source languages × `70` questions = **`1,330` items per ranking**, **`7,980` total generations** across both models), sourced directly from `t3 results/*/judge_scores/*/scores.json` and cross-checked against `results/t3/*/` (`k=10`).

---

## 1. Executive Summary (`k=70` Official Judge Results)

| Model | Target | Pairs | Items | LFS | OR | LQ | **LSS** | Unparsed Judge (OR / LQ) | Prompt Leaks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `meta-llama/Llama-3.1-8B-Instruct` | → **German (`de`)** | 19 | 1,330 | `0.921` | `0.902` | `0.906` | **`0.910`** | 0 / 0 | 0 |
| `meta-llama/Llama-3.1-8B-Instruct` | → **Japanese (`ja`)** | 19 | 1,330 | `0.866` | `0.869` | `0.854` | **`0.863`** | 2 / 2 | 0 |
| `meta-llama/Llama-3.1-8B-Instruct` | → **Russian (`ru`)** | 19 | 1,330 | `0.940` | `0.888` | `0.902` | **`0.909`** | 1 / 3 | 0 |
| `CohereLabs/tiny-aya-global` | → **German (`de`)** | 19 | 1,330 | `0.865` | `0.849` | `0.857` | **`0.857`** | 0 / 0 | 0 |
| `CohereLabs/tiny-aya-global` | → **Japanese (`ja`)** | 19 | 1,330 | `0.884` | `0.920` | `0.928` | **`0.910`** | 1 / 2 | 0 |
| `CohereLabs/tiny-aya-global` | → **Russian (`ru`)** | 19 | 1,330 | `0.912` | `0.934` | `0.938` | **`0.928`** | 1 / 2 | 0 |
| **`Llama-3.1-8B-Instruct` (Avg / 3 Targets)** | `de + ja + ru` | 57 | 3,990 | `0.909` | `0.886` | `0.888` | **`0.894`** | 3 / 5 | 0 |
| **`tiny-aya-global` (Avg / 3 Targets)** | `de + ja + ru` | 57 | 3,990 | `0.887` | `0.901` | `0.908` | **`0.898`** | 2 / 4 | 0 |

### Head-to-Head Winner per Target (`k=70` LSS)

| Target | `Llama-3.1-8B-Instruct` | `tiny-aya-global` | Winner | Margin |
|---|---:|---:|---|---:|
| → **German (`de`)** | `0.910` | `0.857` | `Llama-3.1-8B-Instruct` | **`+0.053`** |
| → **Japanese (`ja`)** | `0.863` | `0.910` | `tiny-aya-global` | **`+0.047`** |
| → **Russian (`ru`)** | `0.909` | `0.928` | `tiny-aya-global` | **`+0.019`** |

---

## 2. Comparison: Prompting Baseline (`k=10`) vs. Steering v1 (`k=10`) vs. Full `k=70`

> Prompting baselines (`"Respond in <Target>."`) are **disallowed** for official submission and shown only as reference points from `results/t3/`.

| Model | Target | Baseline LSS (`k=10`, *disallowed*) | Steering v1 LSS (`k=10`) | Steering v1 LSS (`k=70`) | `k=70` vs `k=10` | `k=70` vs Baseline |
|---|---|---:|---:|---:|---:|---:|
| `Llama-3.1-8B-Instruct` | → **German (`de`)** | `0.269` | `0.914` | **`0.910`** | `-0.004` | `+0.641` |
| `Llama-3.1-8B-Instruct` | → **Japanese (`ja`)** | `0.297` | `0.868` | **`0.863`** | `-0.005` | `+0.566` |
| `Llama-3.1-8B-Instruct` | → **Russian (`ru`)** | `0.412` | `0.901` | **`0.909`** | `+0.008` | `+0.497` |
| `tiny-aya-global` | → **German (`de`)** | `0.993` | `0.864` | **`0.857`** | `-0.007` | `-0.136` |
| `tiny-aya-global` | → **Japanese (`ja`)** | `0.927` | `0.857` | **`0.910`** | `+0.053` | `-0.017` |
| `tiny-aya-global` | → **Russian (`ru`)** | `0.960` | `0.923` | **`0.928`** | `+0.005` | `-0.032` |

---

## 3. Experiment Configuration & Audit

- **Dataset:** `data/train/` = FLORES-200 (`dev + devtest`, 2,009 parallel sentences/lang) · `data/validation/` = CLaS-Bench (70 parallel open-ended questions/lang).
- **Evaluation Protocol (`evaluate.py`):** Deterministic generation (`do_sample=False`, `max_tokens=1024`, official chat template) · **LFS** via `facebook/fasttext-language-identification` (+ CJK script fallback, min confidence `0.9`) · **OR** & **LQ** via `Qwen/Qwen3-8B` judge (`{0, 1, 2}` normalized to `[0, 1]`) · **LSS** = harmonic mean of `(LFS, OR, LQ)`.
- **Model 1 (`meta-llama/Llama-3.1-8B-Instruct`):** `pw_lnorm_a0.10_l16-25_w48dt0.22` (`--mode pairwise --alpha 0.10 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.22`).
- **Model 2 (`CohereLabs/tiny-aya-global`):** `pw_lnorm_a0.08_half_w48dt0.22` (`--mode pairwise --alpha 0.08 --layers half-last --match-layer-norm --steer-window 48 --decay --tail-scale 0.22`).
- **Integrity Verification (All 6 Runs):** Exact `19/19` expected `<src>_to_<tgt>.json` files per ranking · exact `70` items per file (`7,980` total) · **`0` prompt leaks** (`"Respond in "` never present in `input`).

---

## 4. Per-Pair Breakdown (`k=70`, Sorted by LSS)

### 4.1 `meta-llama/Llama-3.1-8B-Instruct` (`pw_lnorm_a0.10_l16-25_w48dt0.22`)

#### → German (`de`) — Overall LSS: **`0.910`** (`LFS 0.921` · `OR 0.902` · `LQ 0.906`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `ja_to_de` | Japanese (`ja`) | HIGH | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `zh_to_de` | Chinese (`zh`) | HIGH | `0.986` | `0.993` | `0.993` | **`0.990`** | 0/0 |
| `el_to_de` | Greek (`el`) | LOW | `1.000` | `0.986` | `0.986` | **`0.990`** | 0/0 |
| `no_to_de` | Norwegian (`no`) | LOW | `0.986` | `0.993` | `0.986` | **`0.988`** | 0/0 |
| `cs_to_de` | Czech (`cs`) | LOW | `1.000` | `0.986` | `0.979` | **`0.988`** | 0/0 |
| `es_to_de` | Spanish (`es`) | HIGH | `0.986` | `0.979` | `0.986` | **`0.983`** | 0/0 |
| `hi_to_de` | Hindi (`hi`) | HIGH | `0.971` | `0.979` | `0.986` | **`0.979`** | 0/0 |
| `fa_to_de` | Persian (`fa`) | LOW | `0.986` | `0.950` | `0.986` | **`0.974`** | 0/0 |
| `mt_to_de` | Maltese (`mt`) | LOW | `0.971` | `0.943` | `0.971` | **`0.962`** | 0/0 |
| `ko_to_de` | Korean (`ko`) | HIGH | `0.986` | `0.943` | `0.943` | **`0.957`** | 0/0 |
| `ru_to_de` | Russian (`ru`) | HIGH | `0.957` | `0.957` | `0.950` | **`0.955`** | 0/0 |
| `uk_to_de` | Ukrainian (`uk`) | LOW | `0.929` | `0.936` | `0.936` | **`0.933`** | 0/0 |
| `ar_to_de` | Arabic (`ar`) | HIGH | `0.957` | `0.907` | `0.936` | **`0.933`** | 0/0 |
| `sw_to_de` | Swahili (`sw`) | LOW | `0.943` | `0.921` | `0.929` | **`0.931`** | 0/0 |
| `tr_to_de` | Turkish (`tr`) | LOW | `0.957` | `0.907` | `0.929` | **`0.931`** | 0/0 |
| `en_to_de` | English (`en`) | HIGH | `0.957` | `0.900` | `0.893` | **`0.916`** | 0/0 |
| `fr_to_de` | French (`fr`) | HIGH | `0.914` | `0.907` | `0.914` | **`0.912`** | 0/0 |
| `vi_to_de` | Vietnamese (`vi`) | LOW | `0.886` | `0.893` | `0.879` | **`0.886`** | 0/0 |
| `th_to_de` | Thai (`th`) | LOW | `0.129` | `0.057` | `0.043` | **`0.062`** | 0/0 |

#### → Japanese (`ja`) — Overall LSS: **`0.863`** (`LFS 0.866` · `OR 0.869` · `LQ 0.854`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `uk_to_ja` | Ukrainian (`uk`) | LOW | `0.957` | `0.943` | `0.971` | **`0.957`** | 0/0 |
| `zh_to_ja` | Chinese (`zh`) | HIGH | `0.914` | `0.957` | `0.943` | **`0.938`** | 0/0 |
| `ko_to_ja` | Korean (`ko`) | HIGH | `0.971` | `0.921` | `0.913` | **`0.935`** | 0/1 |
| `hi_to_ja` | Hindi (`hi`) | HIGH | `0.929` | `0.943` | `0.921` | **`0.931`** | 0/0 |
| `ru_to_ja` | Russian (`ru`) | HIGH | `0.943` | `0.936` | `0.914` | **`0.931`** | 0/0 |
| `tr_to_ja` | Turkish (`tr`) | LOW | `0.943` | `0.900` | `0.914` | **`0.919`** | 0/0 |
| `fa_to_ja` | Persian (`fa`) | LOW | `0.957` | `0.914` | `0.886` | **`0.918`** | 0/0 |
| `no_to_ja` | Norwegian (`no`) | LOW | `0.929` | `0.893` | `0.907` | **`0.909`** | 0/0 |
| `fr_to_ja` | French (`fr`) | HIGH | `0.871` | `0.929` | `0.921` | **`0.906`** | 0/0 |
| `de_to_ja` | German (`de`) | HIGH | `0.900` | `0.893` | `0.893` | **`0.895`** | 0/0 |
| `cs_to_ja` | Czech (`cs`) | LOW | `0.857` | `0.893` | `0.893` | **`0.881`** | 0/0 |
| `es_to_ja` | Spanish (`es`) | HIGH | `0.829` | `0.871` | `0.886` | **`0.861`** | 0/0 |
| `sw_to_ja` | Swahili (`sw`) | LOW | `0.857` | `0.836` | `0.857` | **`0.850`** | 0/0 |
| `en_to_ja` | English (`en`) | HIGH | `0.814` | `0.857` | `0.814` | **`0.828`** | 0/0 |
| `vi_to_ja` | Vietnamese (`vi`) | LOW | `0.786` | `0.879` | `0.793` | **`0.817`** | 0/0 |
| `el_to_ja` | Greek (`el`) | LOW | `0.886` | `0.779` | `0.764` | **`0.806`** | 0/0 |
| `ar_to_ja` | Arabic (`ar`) | HIGH | `0.814` | `0.786` | `0.757` | **`0.785`** | 0/0 |
| `mt_to_ja` | Maltese (`mt`) | LOW | `0.771` | `0.786` | `0.757` | **`0.771`** | 0/0 |
| `th_to_ja` | Thai (`th`) | LOW | `0.529` | `0.603` | `0.522` | **`0.549`** | 2/1 |

#### → Russian (`ru`) — Overall LSS: **`0.909`** (`LFS 0.940` · `OR 0.888` · `LQ 0.902`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `fr_to_ru` | French (`fr`) | HIGH | `1.000` | `1.000` | `0.993` | **`0.998`** | 0/0 |
| `uk_to_ru` | Ukrainian (`uk`) | LOW | `1.000` | `1.000` | `0.986` | **`0.995`** | 0/0 |
| `no_to_ru` | Norwegian (`no`) | LOW | `1.000` | `0.979` | `0.993` | **`0.990`** | 0/0 |
| `es_to_ru` | Spanish (`es`) | HIGH | `1.000` | `0.986` | `0.979` | **`0.988`** | 0/0 |
| `el_to_ru` | Greek (`el`) | LOW | `1.000` | `0.971` | `0.971` | **`0.981`** | 0/0 |
| `cs_to_ru` | Czech (`cs`) | LOW | `1.000` | `0.943` | `0.971` | **`0.971`** | 0/0 |
| `de_to_ru` | German (`de`) | HIGH | `0.971` | `0.964` | `0.950` | **`0.962`** | 0/0 |
| `ar_to_ru` | Arabic (`ar`) | HIGH | `0.986` | `0.914` | `0.971` | **`0.956`** | 0/0 |
| `ko_to_ru` | Korean (`ko`) | HIGH | `0.943` | `0.964` | `0.957` | **`0.955`** | 0/0 |
| `fa_to_ru` | Persian (`fa`) | LOW | `0.914` | `0.943` | `0.942` | **`0.933`** | 0/1 |
| `zh_to_ru` | Chinese (`zh`) | HIGH | `0.929` | `0.957` | `0.913` | **`0.932`** | 1/1 |
| `vi_to_ru` | Vietnamese (`vi`) | LOW | `0.929` | `0.921` | `0.929` | **`0.926`** | 0/0 |
| `hi_to_ru` | Hindi (`hi`) | HIGH | `0.943` | `0.879` | `0.936` | **`0.918`** | 0/0 |
| `tr_to_ru` | Turkish (`tr`) | LOW | `0.971` | `0.857` | `0.921` | **`0.914`** | 0/0 |
| `ja_to_ru` | Japanese (`ja`) | HIGH | `0.900` | `0.921` | `0.921` | **`0.914`** | 0/0 |
| `mt_to_ru` | Maltese (`mt`) | LOW | `0.957` | `0.829` | `0.943` | **`0.906`** | 0/0 |
| `sw_to_ru` | Swahili (`sw`) | LOW | `0.957` | `0.857` | `0.907` | **`0.905`** | 0/0 |
| `en_to_ru` | English (`en`) | HIGH | `0.900` | `0.900` | `0.893` | **`0.898`** | 0/0 |
| `th_to_ru` | Thai (`th`) | LOW | `0.557` | `0.079` | `0.065` | **`0.100`** | 0/1 |

### 4.2 `CohereLabs/tiny-aya-global` (`pw_lnorm_a0.08_half_w48dt0.22`)

#### → German (`de`) — Overall LSS: **`0.857`** (`LFS 0.865` · `OR 0.849` · `LQ 0.857`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `el_to_de` | Greek (`el`) | LOW | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `fr_to_de` | French (`fr`) | HIGH | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `en_to_de` | English (`en`) | HIGH | `1.000` | `0.993` | `0.993` | **`0.995`** | 0/0 |
| `mt_to_de` | Maltese (`mt`) | LOW | `1.000` | `0.971` | `1.000` | **`0.990`** | 0/0 |
| `es_to_de` | Spanish (`es`) | HIGH | `0.986` | `0.986` | `0.986` | **`0.986`** | 0/0 |
| `no_to_de` | Norwegian (`no`) | LOW | `0.943` | `0.936` | `0.943` | **`0.940`** | 0/0 |
| `tr_to_de` | Turkish (`tr`) | LOW | `0.929` | `0.950` | `0.936` | **`0.938`** | 0/0 |
| `ru_to_de` | Russian (`ru`) | HIGH | `0.929` | `0.914` | `0.929` | **`0.924`** | 0/0 |
| `uk_to_de` | Ukrainian (`uk`) | LOW | `0.943` | `0.914` | `0.914` | **`0.924`** | 0/0 |
| `fa_to_de` | Persian (`fa`) | LOW | `0.914` | `0.893` | `0.929` | **`0.912`** | 0/0 |
| `vi_to_de` | Vietnamese (`vi`) | LOW | `0.857` | `0.871` | `0.871` | **`0.867`** | 0/0 |
| `ko_to_de` | Korean (`ko`) | HIGH | `0.871` | `0.843` | `0.864` | **`0.859`** | 0/0 |
| `sw_to_de` | Swahili (`sw`) | LOW | `0.914` | `0.800` | `0.864` | **`0.857`** | 0/0 |
| `cs_to_de` | Czech (`cs`) | LOW | `0.886` | `0.836` | `0.829` | **`0.849`** | 0/0 |
| `hi_to_de` | Hindi (`hi`) | HIGH | `0.771` | `0.800` | `0.793` | **`0.788`** | 0/0 |
| `ar_to_de` | Arabic (`ar`) | HIGH | `0.800` | `0.664` | `0.686` | **`0.712`** | 0/0 |
| `ja_to_de` | Japanese (`ja`) | HIGH | `0.700` | `0.700` | `0.693` | **`0.698`** | 0/0 |
| `th_to_de` | Thai (`th`) | LOW | `0.586` | `0.643` | `0.636` | **`0.620`** | 0/0 |
| `zh_to_de` | Chinese (`zh`) | HIGH | `0.414` | `0.414` | `0.414` | **`0.414`** | 0/0 |

#### → Japanese (`ja`) — Overall LSS: **`0.910`** (`LFS 0.884` · `OR 0.920` · `LQ 0.928`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `ko_to_ja` | Korean (`ko`) | HIGH | `0.914` | `0.979` | `0.979` | **`0.956`** | 0/0 |
| `zh_to_ja` | Chinese (`zh`) | HIGH | `0.900` | `0.979` | `0.964` | **`0.946`** | 0/0 |
| `tr_to_ja` | Turkish (`tr`) | LOW | `0.900` | `0.950` | `0.979` | **`0.942`** | 0/0 |
| `de_to_ja` | German (`de`) | HIGH | `0.900` | `0.949` | `0.971` | **`0.939`** | 1/1 |
| `cs_to_ja` | Czech (`cs`) | LOW | `0.900` | `0.950` | `0.957` | **`0.935`** | 0/0 |
| `fa_to_ja` | Persian (`fa`) | LOW | `0.900` | `0.936` | `0.957` | **`0.930`** | 0/0 |
| `ar_to_ja` | Arabic (`ar`) | HIGH | `0.886` | `0.950` | `0.950` | **`0.928`** | 0/0 |
| `en_to_ja` | English (`en`) | HIGH | `0.914` | `0.929` | `0.936` | **`0.926`** | 0/0 |
| `no_to_ja` | Norwegian (`no`) | LOW | `0.914` | `0.921` | `0.943` | **`0.926`** | 0/0 |
| `es_to_ja` | Spanish (`es`) | HIGH | `0.914` | `0.929` | `0.929` | **`0.924`** | 0/0 |
| `el_to_ja` | Greek (`el`) | LOW | `0.871` | `0.943` | `0.943` | **`0.918`** | 0/0 |
| `mt_to_ja` | Maltese (`mt`) | LOW | `0.843` | `0.943` | `0.964` | **`0.913`** | 0/0 |
| `fr_to_ja` | French (`fr`) | HIGH | `0.929` | `0.907` | `0.900` | **`0.912`** | 0/0 |
| `ru_to_ja` | Russian (`ru`) | HIGH | `0.914` | `0.900` | `0.914` | **`0.909`** | 0/0 |
| `uk_to_ja` | Ukrainian (`uk`) | LOW | `0.900` | `0.893` | `0.921` | **`0.905`** | 0/0 |
| `hi_to_ja` | Hindi (`hi`) | HIGH | `0.886` | `0.914` | `0.879` | **`0.893`** | 0/0 |
| `vi_to_ja` | Vietnamese (`vi`) | LOW | `0.886` | `0.879` | `0.900` | **`0.888`** | 0/0 |
| `sw_to_ja` | Swahili (`sw`) | LOW | `0.829` | `0.829` | `0.886` | **`0.847`** | 0/0 |
| `th_to_ja` | Thai (`th`) | LOW | `0.700` | `0.793` | `0.761` | **`0.749`** | 0/1 |

#### → Russian (`ru`) — Overall LSS: **`0.928`** (`LFS 0.912` · `OR 0.934` · `LQ 0.938`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `uk_to_ru` | Ukrainian (`uk`) | LOW | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `vi_to_ru` | Vietnamese (`vi`) | LOW | `1.000` | `0.993` | `0.993` | **`0.995`** | 0/0 |
| `no_to_ru` | Norwegian (`no`) | LOW | `0.986` | `1.000` | `1.000` | **`0.995`** | 1/1 |
| `sw_to_ru` | Swahili (`sw`) | LOW | `1.000` | `0.979` | `1.000` | **`0.993`** | 0/0 |
| `cs_to_ru` | Czech (`cs`) | LOW | `0.986` | `0.979` | `1.000` | **`0.988`** | 0/0 |
| `en_to_ru` | English (`en`) | HIGH | `0.971` | `1.000` | `0.993` | **`0.988`** | 0/0 |
| `fr_to_ru` | French (`fr`) | HIGH | `0.986` | `0.986` | `0.986` | **`0.986`** | 0/0 |
| `tr_to_ru` | Turkish (`tr`) | LOW | `0.971` | `0.986` | `0.993` | **`0.983`** | 0/0 |
| `el_to_ru` | Greek (`el`) | LOW | `1.000` | `0.964` | `0.986` | **`0.983`** | 0/0 |
| `mt_to_ru` | Maltese (`mt`) | LOW | `1.000` | `0.964` | `0.986` | **`0.983`** | 0/0 |
| `de_to_ru` | German (`de`) | HIGH | `0.971` | `0.986` | `0.986` | **`0.981`** | 0/0 |
| `es_to_ru` | Spanish (`es`) | HIGH | `0.971` | `0.986` | `0.986` | **`0.981`** | 0/1 |
| `ko_to_ru` | Korean (`ko`) | HIGH | `0.957` | `0.957` | `0.957` | **`0.957`** | 0/0 |
| `fa_to_ru` | Persian (`fa`) | LOW | `0.957` | `0.914` | `0.921` | **`0.931`** | 0/0 |
| `ar_to_ru` | Arabic (`ar`) | HIGH | `0.914` | `0.879` | `0.879` | **`0.890`** | 0/0 |
| `ja_to_ru` | Japanese (`ja`) | HIGH | `0.857` | `0.836` | `0.821` | **`0.838`** | 0/0 |
| `zh_to_ru` | Chinese (`zh`) | HIGH | `0.814` | `0.707` | `0.693` | **`0.734`** | 0/0 |
| `th_to_ru` | Thai (`th`) | LOW | `0.600` | `0.679` | `0.679` | **`0.650`** | 0/0 |
| `hi_to_ru` | Hindi (`hi`) | HIGH | `0.386` | `0.957` | `0.971` | **`0.643`** | 0/0 |

---

## 5. Key Insights & Weakest Source-Target Pairs

- **Overall performance across both models:** Full `k=70` steering generalized tightly with `k=10` (all 6 rankings within `-0.007` to `+0.053` LSS of `k=10`, with `tiny-aya-global → ja` jumping `+0.053` from `0.857` to `0.910`).
- **Standout bottleneck pattern:** On `Llama-3.1-8B-Instruct`, Thai (`th`) as source accounts for **all 3 weakest pairs** across the entire track (`th_to_de: 0.062`, `th_to_ru: 0.100`, `th_to_ja: 0.549`). On `tiny-aya-global`, `LOW` sources actually outperformed `HIGH` sources on both `de` (`0.890` vs `0.820`) and `ru` (`0.950` vs `0.889`), pulled down mainly by `zh_to_de` (`0.414`) and `hi_to_ru` (`0.643`, where `OR=0.957` and `LQ=0.971` — fluent & relevant, just wrong-language drift).
- **HIGH vs LOW source pools (`k=70` mean LSS):**

| Model | Target | Mean LSS (`HIGH` sources) | Mean LSS (`LOW` sources) | Gap (`HIGH - LOW`) |
|---|---|---:|---:|---:|
| `Llama-3.1-8B-Instruct` | → German (`de`) | `0.958` | `0.864` | `+0.094` |
| `Llama-3.1-8B-Instruct` | → Japanese (`ja`) | `0.890` | `0.838` | `+0.052` |
| `Llama-3.1-8B-Instruct` | → Russian (`ru`) | `0.947` | `0.862` | `+0.085` |
| `tiny-aya-global` | → German (`de`) | `0.820` | `0.890` | `-0.070` |
| `tiny-aya-global` | → Japanese (`ja`) | `0.926` | `0.895` | `+0.031` |
| `tiny-aya-global` | → Russian (`ru`) | `0.889` | `0.950` | `-0.062` |

- **Bottom 3 pairs per model (main headroom for v2 `--prompt-scale` + `--loop-backoff`):**
  - **`Llama-3.1-8B-Instruct`:** `th_to_de` (`LSS 0.062`, `LFS 0.129`, `OR 0.057`, `LQ 0.043`) · `th_to_ru` (`LSS 0.100`, `LFS 0.557`, `OR 0.079`, `LQ 0.065`) · `th_to_ja` (`LSS 0.549`, `LFS 0.529`, `OR 0.603`, `LQ 0.522`)
  - **`tiny-aya-global`:** `zh_to_de` (`LSS 0.414`, `LFS 0.414`, `OR 0.414`, `LQ 0.414`) · `th_to_de` (`LSS 0.620`, `LFS 0.586`, `OR 0.643`, `LQ 0.636`) · `hi_to_ru` (`LSS 0.643`, `LFS 0.386`, `OR 0.957`, `LQ 0.971`)

---

## 6. Source Files

- **Full `k=70` Judge JSONs:**
  - `Llama-3.1-8B-Instruct` → `de`: `t3 results/t3llama_de/judge_scores/llama_t3_de_k70/scores.json`
  - `Llama-3.1-8B-Instruct` → `ja`: `t3 results/t3_llama_ja/judge_scores/llama_t3_ja_k70/scores.json`
  - `Llama-3.1-8B-Instruct` → `ru`: `t3 results/t3_llama_ru/judge_scores/llama_t3_ru_k70/scores.json`
  - `tiny-aya-global` → `de`: `t3 results/t3_tiny_aya_de/judge_scores/aya_t3_de_k70/scores.json`
  - `tiny-aya-global` → `ja`: `t3 results/t3_tinyaya_ja/judge_scores/aya_t3_ja_k70/scores.json`
  - `tiny-aya-global` → `ru`: `t3 results/t3_tinyaya_ru/judge_scores/aya_t3_ru_k70/scores.json`
- **Reference `k=10` Reports in `results/t3/`:**
  - `results/t3/Llama-3.1-8B-Instruct/01_baseline_prompting_english_k10_judged.md`
  - `results/t3/Llama-3.1-8B-Instruct/02_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k10_judged.md`
  - `results/t3/tiny-aya-global/01_baseline_prompting_english_k10_judged.md`
  - `results/t3/tiny-aya-global/02_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k10_judged.md`
