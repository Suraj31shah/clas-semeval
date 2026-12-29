# Track 3 — `CohereLabs/tiny-aya-global` — Steering v1 (`pw_lnorm_a0.08_half_w48dt0.22`, `k=70` Complete, Judged)

Full **all-question** Track 3 evaluation: **19 source languages** (`HIGH + LOW` excluding target) → each Track 3 target (`de`, `ja`, `ru`), **70 questions per pair** (`1,330` items per target; `3,990` total generations across the 3 rankings, **0 prompt leaks**, **2/4 unparsed judge outputs** out of 3,990), scored with the full `Qwen/Qwen3-8B` judge (`results/t3/resultoft3.md`).

## Complete `k=70` Results (`3,990` items total)

| Target | Pairs | Items | LFS | OR | LQ | **LSS (`k=70`)** | `k=10` LSS | Baseline LSS *(disallowed)* | Llama `k=70` LSS |
|---|---|---|---|---|---|---|---|---|---|
| → **German (`de`)** | 19 | 1,330 | `0.865` | `0.849` | `0.857` | **`0.857`** | `0.864` | `0.993` | `0.910` |
| → **Japanese (`ja`)** | 19 | 1,330 | **`0.884`** | `0.920` | `0.928` | **`0.910`** | `0.857` | `0.927` | `0.863` |
| → **Russian (`ru`)** | 19 | 1,330 | **`0.912`** | `0.934` | `0.938` | **`0.928`** | `0.923` | `0.960` | `0.909` |
| **3-Target Average** | **57** | **3,990** | `0.887` | `0.901` | `0.908` | **`0.898`** | `0.881` | `0.960` | `0.894` |

## Observations (`k=70` vs `k=10` & Source Pools)
- **Japanese surged `+0.053` LSS (`0.857 → 0.910`):** `LFS` jumped **`+0.105`** (`0.779 → 0.884`, beating even `tiny-aya-global` prompting `LFS` `0.811`), and `LQ` rose `+0.036` (`0.892 → 0.928`), taking #1 over Llama-3.1 `k=70` (`0.863`).
- **Russian rose `+0.005` LSS (`0.923 → 0.928`):** Strongest overall Track 3 ranking across both models (`0.912` LFS vs prompting `0.889`), beating Llama-3.1 `k=70` (`0.909`).
- **German held steady (`0.864 → 0.857`):** Consistent across all 1,330 items (`Llama-3.1` led German at `0.910`).
- **HIGH vs LOW source pools (`k=70` mean LSS):** `LOW` sources outperformed `HIGH` sources on both `de` (`0.890` vs `0.820`) and `ru` (`0.950` vs `0.889`), while `HIGH` led slightly on `ja` (`0.926` vs `0.895`).
- **Bottom 3 pairs (`k=70`):** `zh_to_de` (`0.414` LSS), `th_to_de` (`0.620` LSS), and `hi_to_ru` (`0.643` LSS — `OR=0.957, LQ=0.971`, fluent & relevant but `LFS=0.386`).

---

## Per-Pair `k=70` Breakdown (Sorted by LSS)

### → German (`de`) — Overall LSS: **`0.857`** (`LFS 0.865` · `OR 0.849` · `LQ 0.857`)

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

### → Japanese (`ja`) — Overall LSS: **`0.910`** (`LFS 0.884` · `OR 0.920` · `LQ 0.928`)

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

### → Russian (`ru`) — Overall LSS: **`0.928`** (`LFS 0.912` · `OR 0.934` · `LQ 0.938`)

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
