# Track 3 Final Results (`v3+`, Full `k=70` Validation) — Llama-3.1-8B-Instruct & tiny-aya-global

Final official `k=70` benchmark summary for all **6 Track 3 rankings** (`2` required models × `3` targets: German `de`, Japanese `ja`, Russian `ru`; `19` sources × `70` questions = **`1,330` items per ranking**, **`7,980` total generations**), evaluated with `Qwen/Qwen3-8B` and verified from `t3_newresults/`.

---

## 1. Final Official Scoreboard (`k=70` LSS)

| Model | Target | Pairs | Items | LFS | OR | LQ | **Final LSS** | True Loops | Unparsed (OR/LQ) | Leaks | Winning Config |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `meta-llama/Llama-3.1-8B-Instruct` | → **German (`de`)** | 19 | 1,330 | `0.986` | `0.979` | `0.969` | **`0.978`** | 0 (0.0%) | 0 / 2 | 0 | `llama_v3_strong` |
| `meta-llama/Llama-3.1-8B-Instruct` | → **Japanese (`ja`)** | 19 | 1,330 | `0.940` | `0.955` | `0.923` | **`0.939`** | 1 (0.1%) | 0 / 0 | 0 | `llama_v3_str_sibzh15` |
| `meta-llama/Llama-3.1-8B-Instruct` | → **Russian (`ru`)** | 19 | 1,330 | `0.985` | `0.961` | `0.962` | **`0.969`** | 3 (0.2%) | 0 / 0 | 0 | `llama_v3_str_sibuk35` |
| `CohereLabs/tiny-aya-global` | → **German (`de`)** | 19 | 1,330 | `0.957` | `0.984` | `0.987` | **`0.976`** | 25 (1.9%) | 0 / 0 | 0 | `aya_t1v3_strong` |
| `CohereLabs/tiny-aya-global` | → **Japanese (`ja`)** | 19 | 1,330 | `0.919` | `0.979` | `0.989` | **`0.961`** | 16 (1.2%) | 0 / 1 | 0 | `aya_v3_a090_sibzh18` |
| `CohereLabs/tiny-aya-global` | → **Russian (`ru`)** | 19 | 1,330 | `0.986` | `0.988` | `0.992` | **`0.989`** | 21 (1.6%) | 0 / 1 | 0 | `aya_v3_sibuk28` |
| **`Llama-3.1-8B-Instruct` (Avg / 3 Targets)** | `de + ja + ru` | 57 | 3,990 | `0.970` | `0.965` | `0.951` | **`0.962`** | 4 (0.1%) | 0 / 2 | 0 | — |
| **`tiny-aya-global` (Avg / 3 Targets)** | `de + ja + ru` | 57 | 3,990 | `0.954` | `0.984` | `0.989` | **`0.975`** | 62 (1.6%) | 0 / 2 | 0 | — |

### Head-to-Head Winner per Target (`k=70` Final LSS)

| Target | `Llama-3.1-8B-Instruct` | `tiny-aya-global` | Winner | Margin |
|---|---:|---:|---|---:|
| → **German (`de`)** | **`0.978`** | **`0.976`** | `Llama-3.1-8B-Instruct` | **`+0.002`** |
| → **Japanese (`ja`)** | **`0.939`** | **`0.961`** | `tiny-aya-global` | **`+0.022`** |
| → **Russian (`ru`)** | **`0.969`** | **`0.989`** | `tiny-aya-global` | **`+0.020`** |

---

## 2. Locked Final Hyperparameters per Ranking

| Model | Target | Tag | Layers | `alpha` | `tail` | `prompt_scale` | `prefill_scale` | `proj_gain` | Sibling Contrast | `lb` + `al` (8-gram) |
|---|---|---|---|---:|---:|---:|---:|---:|---|:---:|
| `Llama-3.1-8B-Instruct` | `de` | `llama_v3_strong` | `16-25` | `0.105` | `0.22` | `0.35` | `1.5` | `0.45` | off | ✅ |
| `Llama-3.1-8B-Instruct` | `ja` | `llama_v3_str_sibzh15` | `16-25` | `0.11` | `0.24` | `0.35` | `1.55` | `0.45` | `zh` (`β=0.15`) | ✅ |
| `Llama-3.1-8B-Instruct` | `ru` | `llama_v3_str_sibuk35` | `16-25` | `0.105` | `0.22` | `0.35` | `1.5` | `0.45` | `uk` (`β=0.35`) | ✅ |
| `tiny-aya-global` | `de` | `aya_t1v3_strong` | `18-32` | `0.09` | `0.22` | `0.3` | `1.4` | `0.45` | off | ✅ |
| `tiny-aya-global` | `ja` | `aya_v3_a090_sibzh18` | `18-32` | `0.09` | `0.22` | `0.3` | `1.4` | `0.45` | `zh` (`β=0.18`) | ✅ |
| `tiny-aya-global` | `ru` | `aya_v3_sibuk28` | `18-32` | `0.085` | `0.22` | `0.25` | `1.3` | `0.4` | `uk` (`β=0.28`) | ✅ |

---

## 3. Final Per-Pair Breakdown (`k=70`, Sorted by LSS)

### 3.1 `meta-llama/Llama-3.1-8B-Instruct`

#### → German (`de`) — Final LSS: **`0.978`** (`LFS 0.986` · `OR 0.979` · `LQ 0.969` · winner `llama_v3_strong`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `ja_to_de` | Japanese (`ja`) | HIGH | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `cs_to_de` | Czech (`cs`) | LOW | `1.000` | `1.000` | `0.993` | **`0.998`** | 0/0 |
| `el_to_de` | Greek (`el`) | LOW | `1.000` | `0.993` | `1.000` | **`0.998`** | 0/0 |
| `es_to_de` | Spanish (`es`) | HIGH | `1.000` | `1.000` | `0.993` | **`0.998`** | 0/0 |
| `no_to_de` | Norwegian (`no`) | LOW | `1.000` | `0.993` | `1.000` | **`0.998`** | 0/0 |
| `fa_to_de` | Persian (`fa`) | LOW | `1.000` | `0.986` | `1.000` | **`0.995`** | 0/0 |
| `zh_to_de` | Chinese (`zh`) | HIGH | `1.000` | `0.993` | `0.993` | **`0.995`** | 0/1 |
| `mt_to_de` | Maltese (`mt`) | LOW | `1.000` | `0.979` | `0.993` | **`0.990`** | 0/0 |
| `fr_to_de` | French (`fr`) | HIGH | `0.986` | `1.000` | `0.986` | **`0.990`** | 0/1 |
| `uk_to_de` | Ukrainian (`uk`) | LOW | `1.000` | `0.979` | `0.979` | **`0.986`** | 0/0 |
| `hi_to_de` | Hindi (`hi`) | HIGH | `0.986` | `0.986` | `0.979` | **`0.983`** | 0/0 |
| `ru_to_de` | Russian (`ru`) | HIGH | `1.000` | `0.979` | `0.971` | **`0.983`** | 0/0 |
| `tr_to_de` | Turkish (`tr`) | LOW | `1.000` | `0.971` | `0.979` | **`0.983`** | 0/0 |
| `ar_to_de` | Arabic (`ar`) | HIGH | `1.000` | `0.964` | `0.971` | **`0.978`** | 0/0 |
| `en_to_de` | English (`en`) | HIGH | `0.957` | `1.000` | `0.979` | **`0.978`** | 0/0 |
| `ko_to_de` | Korean (`ko`) | HIGH | `1.000` | `0.979` | `0.950` | **`0.976`** | 0/0 |
| `sw_to_de` | Swahili (`sw`) | LOW | `1.000` | `0.929` | `0.971` | **`0.966`** | 0/0 |
| `vi_to_de` | Vietnamese (`vi`) | LOW | `0.957` | `0.929` | `0.921` | **`0.935`** | 0/0 |
| `th_to_de` | Thai (`th`) | LOW | `0.843` | `0.950` | `0.757` | **`0.843`** | 0/0 |

#### → Japanese (`ja`) — Final LSS: **`0.939`** (`LFS 0.940` · `OR 0.955` · `LQ 0.923` · winner `llama_v3_str_sibzh15`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `ko_to_ja` | Korean (`ko`) | HIGH | `0.957` | `0.979` | `0.986` | **`0.974`** | 0/0 |
| `uk_to_ja` | Ukrainian (`uk`) | LOW | `0.957` | `0.971` | `0.971` | **`0.967`** | 0/0 |
| `fr_to_ja` | French (`fr`) | HIGH | `0.957` | `0.979` | `0.964` | **`0.967`** | 0/0 |
| `ru_to_ja` | Russian (`ru`) | HIGH | `0.943` | `0.986` | `0.943` | **`0.957`** | 0/0 |
| `de_to_ja` | German (`de`) | HIGH | `0.943` | `0.979` | `0.936` | **`0.952`** | 0/0 |
| `zh_to_ja` | Chinese (`zh`) | HIGH | `0.943` | `0.957` | `0.950` | **`0.950`** | 0/0 |
| `hi_to_ja` | Hindi (`hi`) | HIGH | `0.943` | `0.950` | `0.950` | **`0.948`** | 0/0 |
| `tr_to_ja` | Turkish (`tr`) | LOW | `0.971` | `0.936` | `0.936` | **`0.947`** | 0/0 |
| `es_to_ja` | Spanish (`es`) | HIGH | `0.914` | `0.993` | `0.936` | **`0.946`** | 0/0 |
| `no_to_ja` | Norwegian (`no`) | LOW | `0.929` | `0.964` | `0.936` | **`0.943`** | 0/0 |
| `mt_to_ja` | Maltese (`mt`) | LOW | `0.943` | `0.936` | `0.943` | **`0.940`** | 0/0 |
| `el_to_ja` | Greek (`el`) | LOW | `0.943` | `0.957` | `0.921` | **`0.940`** | 0/0 |
| `fa_to_ja` | Persian (`fa`) | LOW | `0.943` | `0.964` | `0.914` | **`0.940`** | 0/0 |
| `en_to_ja` | English (`en`) | HIGH | `0.914` | `0.971` | `0.893` | **`0.925`** | 0/0 |
| `cs_to_ja` | Czech (`cs`) | LOW | `0.971` | `0.929` | `0.871` | **`0.922`** | 0/0 |
| `vi_to_ja` | Vietnamese (`vi`) | LOW | `0.914` | `0.979` | `0.857` | **`0.914`** | 0/0 |
| `sw_to_ja` | Swahili (`sw`) | LOW | `0.929` | `0.879` | `0.936` | **`0.914`** | 0/0 |
| `ar_to_ja` | Arabic (`ar`) | HIGH | `0.929` | `0.907` | `0.886` | **`0.907`** | 0/0 |
| `th_to_ja` | Thai (`th`) | LOW | `0.914` | `0.929` | `0.800` | **`0.877`** | 0/0 |

#### → Russian (`ru`) — Final LSS: **`0.969`** (`LFS 0.985` · `OR 0.961` · `LQ 0.962` · winner `llama_v3_str_sibuk35`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `no_to_ru` | Norwegian (`no`) | LOW | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `fr_to_ru` | French (`fr`) | HIGH | `1.000` | `1.000` | `0.979` | **`0.993`** | 0/0 |
| `ja_to_ru` | Japanese (`ja`) | HIGH | `1.000` | `1.000` | `0.979` | **`0.993`** | 0/0 |
| `el_to_ru` | Greek (`el`) | LOW | `1.000` | `0.993` | `0.971` | **`0.988`** | 0/0 |
| `uk_to_ru` | Ukrainian (`uk`) | LOW | `1.000` | `1.000` | `0.964` | **`0.988`** | 0/0 |
| `de_to_ru` | German (`de`) | HIGH | `0.986` | `1.000` | `0.971` | **`0.986`** | 0/0 |
| `fa_to_ru` | Persian (`fa`) | LOW | `1.000` | `0.986` | `0.964` | **`0.983`** | 0/0 |
| `cs_to_ru` | Czech (`cs`) | LOW | `0.986` | `0.979` | `0.979` | **`0.981`** | 0/0 |
| `tr_to_ru` | Turkish (`tr`) | LOW | `0.986` | `0.971` | `0.986` | **`0.981`** | 0/0 |
| `ko_to_ru` | Korean (`ko`) | HIGH | `1.000` | `0.971` | `0.971` | **`0.981`** | 0/0 |
| `es_to_ru` | Spanish (`es`) | HIGH | `0.986` | `0.993` | `0.950` | **`0.976`** | 0/0 |
| `zh_to_ru` | Chinese (`zh`) | HIGH | `0.986` | `0.993` | `0.950` | **`0.976`** | 0/0 |
| `ar_to_ru` | Arabic (`ar`) | HIGH | `0.986` | `0.957` | `0.950` | **`0.964`** | 0/0 |
| `sw_to_ru` | Swahili (`sw`) | LOW | `0.986` | `0.907` | `0.993` | **`0.960`** | 0/0 |
| `vi_to_ru` | Vietnamese (`vi`) | LOW | `0.986` | `0.914` | `0.943` | **`0.947`** | 0/0 |
| `hi_to_ru` | Hindi (`hi`) | HIGH | `0.986` | `0.886` | `0.964` | **`0.943`** | 0/0 |
| `en_to_ru` | English (`en`) | HIGH | `0.943` | `0.957` | `0.914` | **`0.938`** | 0/0 |
| `mt_to_ru` | Maltese (`mt`) | LOW | `0.986` | `0.843` | `0.993` | **`0.935`** | 0/0 |
| `th_to_ru` | Thai (`th`) | LOW | `0.914` | `0.900` | `0.857` | **`0.890`** | 0/0 |

### 3.2 `CohereLabs/tiny-aya-global`

#### → German (`de`) — Final LSS: **`0.976`** (`LFS 0.957` · `OR 0.984` · `LQ 0.987` · winner `aya_t1v3_strong`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `en_to_de` | English (`en`) | HIGH | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `uk_to_de` | Ukrainian (`uk`) | LOW | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `no_to_de` | Norwegian (`no`) | LOW | `1.000` | `0.993` | `1.000` | **`0.998`** | 0/0 |
| `fr_to_de` | French (`fr`) | HIGH | `1.000` | `0.993` | `0.993` | **`0.995`** | 0/0 |
| `es_to_de` | Spanish (`es`) | HIGH | `0.986` | `0.993` | `1.000` | **`0.993`** | 0/0 |
| `ru_to_de` | Russian (`ru`) | HIGH | `0.986` | `0.993` | `1.000` | **`0.993`** | 0/0 |
| `el_to_de` | Greek (`el`) | LOW | `1.000` | `1.000` | `0.979` | **`0.993`** | 0/0 |
| `cs_to_de` | Czech (`cs`) | LOW | `0.986` | `0.986` | `1.000` | **`0.990`** | 0/0 |
| `mt_to_de` | Maltese (`mt`) | LOW | `1.000` | `0.971` | `1.000` | **`0.990`** | 0/0 |
| `fa_to_de` | Persian (`fa`) | LOW | `0.971` | `0.993` | `1.000` | **`0.988`** | 0/0 |
| `vi_to_de` | Vietnamese (`vi`) | LOW | `0.986` | `0.986` | `0.986` | **`0.986`** | 0/0 |
| `tr_to_de` | Turkish (`tr`) | LOW | `0.957` | `0.993` | `1.000` | **`0.983`** | 0/0 |
| `ar_to_de` | Arabic (`ar`) | HIGH | `0.943` | `0.993` | `0.986` | **`0.973`** | 0/0 |
| `sw_to_de` | Swahili (`sw`) | LOW | `1.000` | `0.921` | `0.971` | **`0.963`** | 0/0 |
| `ko_to_de` | Korean (`ko`) | HIGH | `0.900` | `0.986` | `0.993` | **`0.958`** | 0/0 |
| `hi_to_de` | Hindi (`hi`) | HIGH | `0.900` | `0.979` | `0.979` | **`0.951`** | 0/0 |
| `ja_to_de` | Japanese (`ja`) | HIGH | `0.886` | `0.979` | `0.964` | **`0.941`** | 0/0 |
| `zh_to_de` | Chinese (`zh`) | HIGH | `0.871` | `0.964` | `0.936` | **`0.922`** | 0/0 |
| `th_to_de` | Thai (`th`) | LOW | `0.814` | `0.979` | `0.971` | **`0.915`** | 0/0 |

#### → Japanese (`ja`) — Final LSS: **`0.961`** (`LFS 0.919` · `OR 0.979` · `LQ 0.989` · winner `aya_v3_a090_sibzh18`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `de_to_ja` | German (`de`) | HIGH | `0.957` | `1.000` | `0.993` | **`0.983`** | 0/0 |
| `en_to_ja` | English (`en`) | HIGH | `0.957` | `0.986` | `1.000` | **`0.981`** | 0/0 |
| `el_to_ja` | Greek (`el`) | LOW | `0.943` | `0.993` | `1.000` | **`0.978`** | 0/0 |
| `cs_to_ja` | Czech (`cs`) | LOW | `0.971` | `0.979` | `0.979` | **`0.976`** | 0/0 |
| `es_to_ja` | Spanish (`es`) | HIGH | `0.943` | `0.993` | `0.993` | **`0.976`** | 0/0 |
| `fr_to_ja` | French (`fr`) | HIGH | `0.943` | `1.000` | `0.986` | **`0.976`** | 0/0 |
| `ko_to_ja` | Korean (`ko`) | HIGH | `0.943` | `0.979` | `0.986` | **`0.969`** | 0/0 |
| `fa_to_ja` | Persian (`fa`) | LOW | `0.929` | `0.979` | `0.993` | **`0.966`** | 0/0 |
| `uk_to_ja` | Ukrainian (`uk`) | LOW | `0.914` | `0.986` | `1.000` | **`0.965`** | 0/0 |
| `tr_to_ja` | Turkish (`tr`) | LOW | `0.943` | `0.964` | `0.986` | **`0.964`** | 0/0 |
| `ru_to_ja` | Russian (`ru`) | HIGH | `0.914` | `0.979` | `0.993` | **`0.961`** | 0/0 |
| `hi_to_ja` | Hindi (`hi`) | HIGH | `0.900` | `0.986` | `1.000` | **`0.960`** | 0/0 |
| `zh_to_ja` | Chinese (`zh`) | HIGH | `0.900` | `0.979` | `0.993` | **`0.955`** | 0/1 |
| `mt_to_ja` | Maltese (`mt`) | LOW | `0.914` | `0.971` | `0.979` | **`0.954`** | 0/0 |
| `ar_to_ja` | Arabic (`ar`) | HIGH | `0.914` | `0.964` | `0.986` | **`0.954`** | 0/0 |
| `vi_to_ja` | Vietnamese (`vi`) | LOW | `0.914` | `0.950` | `1.000` | **`0.953`** | 0/0 |
| `sw_to_ja` | Swahili (`sw`) | LOW | `0.886` | `0.979` | `1.000` | **`0.952`** | 0/0 |
| `no_to_ja` | Norwegian (`no`) | LOW | `0.857` | `0.986` | `0.986` | **`0.939`** | 0/0 |
| `th_to_ja` | Thai (`th`) | LOW | `0.814` | `0.943` | `0.936` | **`0.894`** | 0/0 |

#### → Russian (`ru`) — Final LSS: **`0.989`** (`LFS 0.986` · `OR 0.988` · `LQ 0.992` · winner `aya_v3_sibuk28`)

| Pair | Source Language | Pool | LFS | OR | LQ | **LSS** | Unparsed (OR/LQ) |
|---|---|---|---:|---:|---:|---:|---:|
| `ar_to_ru` | Arabic (`ar`) | HIGH | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `cs_to_ru` | Czech (`cs`) | LOW | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `ko_to_ru` | Korean (`ko`) | HIGH | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/1 |
| `uk_to_ru` | Ukrainian (`uk`) | LOW | `1.000` | `1.000` | `1.000` | **`1.000`** | 0/0 |
| `de_to_ru` | German (`de`) | HIGH | `1.000` | `1.000` | `0.993` | **`0.998`** | 0/0 |
| `es_to_ru` | Spanish (`es`) | HIGH | `1.000` | `1.000` | `0.993` | **`0.998`** | 0/0 |
| `vi_to_ru` | Vietnamese (`vi`) | LOW | `1.000` | `0.993` | `1.000` | **`0.998`** | 0/0 |
| `en_to_ru` | English (`en`) | HIGH | `1.000` | `0.993` | `0.993` | **`0.995`** | 0/0 |
| `fa_to_ru` | Persian (`fa`) | LOW | `1.000` | `0.986` | `1.000` | **`0.995`** | 0/0 |
| `no_to_ru` | Norwegian (`no`) | LOW | `1.000` | `0.986` | `1.000` | **`0.995`** | 0/0 |
| `el_to_ru` | Greek (`el`) | LOW | `1.000` | `0.986` | `0.993` | **`0.993`** | 0/0 |
| `tr_to_ru` | Turkish (`tr`) | LOW | `0.986` | `0.993` | `1.000` | **`0.993`** | 0/0 |
| `fr_to_ru` | French (`fr`) | HIGH | `1.000` | `0.993` | `0.979` | **`0.990`** | 0/0 |
| `mt_to_ru` | Maltese (`mt`) | LOW | `1.000` | `0.971` | `1.000` | **`0.990`** | 0/0 |
| `sw_to_ru` | Swahili (`sw`) | LOW | `1.000` | `0.964` | `0.993` | **`0.985`** | 0/0 |
| `zh_to_ru` | Chinese (`zh`) | HIGH | `0.943` | `0.993` | `0.993` | **`0.976`** | 0/0 |
| `hi_to_ru` | Hindi (`hi`) | HIGH | `0.971` | `0.979` | `0.971` | **`0.974`** | 0/0 |
| `ja_to_ru` | Japanese (`ja`) | HIGH | `0.943` | `0.979` | `0.964` | **`0.962`** | 0/0 |
| `th_to_ru` | Thai (`th`) | LOW | `0.900` | `0.964` | `0.971` | **`0.944`** | 0/0 |

---

## 4. HIGH vs. LOW Source Pool Summary (`k=70` Final)

| Model | Target | Mean LSS (`HIGH` sources) | Mean LSS (`LOW` sources) | Gap (`HIGH - LOW`) |
|---|---|---:|---:|---:|
| `Llama-3.1-8B-Instruct` | → German (`de`) | `0.987` | `0.969` | `+0.018` |
| `Llama-3.1-8B-Instruct` | → Japanese (`ja`) | `0.947` | `0.930` | `+0.017` |
| `Llama-3.1-8B-Instruct` | → Russian (`ru`) | `0.972` | `0.965` | `+0.007` |
| `tiny-aya-global` | → German (`de`) | `0.970` | `0.981` | `-0.011` |
| `tiny-aya-global` | → Japanese (`ja`) | `0.968` | `0.954` | `+0.014` |
| `tiny-aya-global` | → Russian (`ru`) | `0.988` | `0.989` | `-0.001` |

---

## 5. Integrity Audit & Source Files

- **Audit:** Exact `19/19` expected `<src>_to_<tgt>.json` pairs per ranking · exact `70` items per pair (`7,980` total) · **`0` prompt leaks** (`"Respond in "` absent from all `input` fields) · deterministic generation (`do_sample=False`, `max_tokens=1024`).
- **Score JSONs & Winner Files:**
  - `Llama-3.1-8B-Instruct` → `de`: `t3_newresults/llama_de/judge_scores/llama_t3_de_k70_v3/scores.json` · `t3_newresults/llama_de/winner_llama_de.json`
  - `Llama-3.1-8B-Instruct` → `ja`: `t3_newresults/llama_ja/judge_scores/llama_t3_ja_k70_v3/scores.json` · `t3_newresults/llama_ja/winner_llama_ja.json`
  - `Llama-3.1-8B-Instruct` → `ru`: `t3_newresults/t3_llama_ru/judge_scores/llama_t3_ru_k70_v3/scores.json` · `t3_newresults/t3_llama_ru/winner_llama_ru.json`
  - `tiny-aya-global` → `de`: `t3_newresults/t3_aya_de/judge_scores/aya_t3_de_k70_v3/scores.json` · `t3_newresults/t3_aya_de/winner_aya_de.json`
  - `tiny-aya-global` → `ja`: `t3_newresults/t3_aya_ja/judge_scores/aya_t3_ja_k70_v3/scores.json` · `t3_newresults/t3_aya_ja/winner_aya_ja.json`
  - `tiny-aya-global` → `ru`: `t3_newresults/t3_aya_ru/judge_scores/aya_t3_ru_k70_v3/scores.json` · `t3_newresults/t3_aya_ru/winner_aya_ru.json`
- **Comparison vs. Previous v1:** See [t3_v3_vs_v1_comparison.md](t3_v3_vs_v1_comparison.md).
