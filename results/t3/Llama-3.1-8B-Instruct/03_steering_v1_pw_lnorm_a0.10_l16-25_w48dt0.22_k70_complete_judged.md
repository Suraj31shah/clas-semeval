# Track 3 — `meta-llama/Llama-3.1-8B-Instruct` — Steering v1 (`pw_lnorm_a0.10_l16-25_w48dt0.22`, `k=70` Complete, Judged)

Full **all-question** Track 3 evaluation: **19 source languages** (`HIGH + LOW` excluding target) → each Track 3 target (`de`, `ja`, `ru`), **70 questions per pair** (`1,330` items per target; `3,990` total generations across the 3 rankings, **0 prompt leaks**, **3/5 unparsed judge outputs** out of 3,990), scored with the full `Qwen/Qwen3-8B` judge (`results/t3/resultoft3.md`).

## Complete `k=70` Results (`3,990` items total)

| Target | Pairs | Items | LFS | OR | LQ | **LSS (`k=70`)** | `k=10` LSS | Baseline LSS *(disallowed)* | **Gain vs Baseline** |
|---|---|---|---|---|---|---|---|---|---|
| → **German (`de`)** | 19 | 1,330 | `0.921` | `0.902` | `0.906` | **`0.910`** | `0.914` | `0.269` | **`+0.641`** |
| → **Japanese (`ja`)** | 19 | 1,330 | `0.866` | `0.869` | `0.854` | **`0.863`** | `0.868` | `0.297` | **`+0.566`** |
| → **Russian (`ru`)** | 19 | 1,330 | `0.940` | `0.888` | `0.902` | **`0.909`** | `0.901` | `0.412` | **`+0.497`** |
| **3-Target Average** | **57** | **3,990** | `0.909` | `0.886` | `0.888` | **`0.894`** | `0.894` | `0.326` | **`+0.568`** |

## Observations (`k=70` vs `k=10` Generalization & Source Pools)
- **Zero overfitting from `k=10`:** Scaling 7× from `190` to `1,330` questions per target held every Track 3 ranking within `-0.005` to `+0.008` LSS (`de`: `0.914 → 0.910`, `ja`: `0.868 → 0.863`, `ru`: `0.901 → 0.909`; 3-target average identical at `0.894`).
- **Higher Language-Forcing (`LFS`) on all 3 targets at `k=70`:** `de` (`0.916 → 0.921`), `ja` (`0.821 → 0.866`, `+0.045`), and `ru` (`0.926 → 0.940`, `+0.014`).
- **HIGH vs LOW source pools (`k=70` mean LSS):** `de` (`0.958` HIGH vs `0.864` LOW, `+0.094`), `ja` (`0.890` HIGH vs `0.838` LOW, `+0.052`), `ru` (`0.947` HIGH vs `0.862` LOW, `+0.085`).
- **Single-source bottleneck (`th`):** Thai (`th`) accounts for the bottom 3 pairs across all 57 pairs (`th_to_de: 0.062`, `th_to_ru: 0.100`, `th_to_ja: 0.549`).

---

## Per-Pair `k=70` Breakdown (Sorted by LSS)

### → German (`de`) — Overall LSS: **`0.910`** (`LFS 0.921` · `OR 0.902` · `LQ 0.906`)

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

### → Japanese (`ja`) — Overall LSS: **`0.863`** (`LFS 0.866` · `OR 0.869` · `LQ 0.854`)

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

### → Russian (`ru`) — Overall LSS: **`0.909`** (`LFS 0.940` · `OR 0.888` · `LQ 0.902`)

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
