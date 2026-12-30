# Track 3 — `CohereLabs/tiny-aya-global` — Steering v3+ (`k=70` Complete, Judged)

Full **all-question** Track 3 evaluation (`v3+` winning configs): **19 source languages** (`HIGH + LOW` excluding target) → each Track 3 target (`de`, `ja`, `ru`), **70 questions per pair** (`1,330` items per target; `3,990` total generations across the 3 rankings, **0 prompt leaks**, **62 true loops (1.6%)**, **0/2 unparsed judge outputs**), scored with `Qwen/Qwen3-8B` (`t3 results/t3_final_scores_v3.md`).

## Complete `k=70` Results (`3,990` items total)

| Target | Tag | Layers | `alpha` | `tail` | `ps` | `pfs` | `pg` | Sibling Contrast | LFS | OR | LQ | **LSS (`k=70`)** | vs `v1` (`k=70`) |
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| → **German (`de`)** | `aya_t1v3_strong` | `18-32` | `0.090` | `0.22` | `0.30` | `1.40` | `0.45` | off | `0.957` | `0.984` | `0.987` | **`0.976`** | **`+0.119`** |
| → **Japanese (`ja`)** | `aya_v3_a090_sibzh18` | `18-32` | `0.090` | `0.22` | `0.30` | `1.40` | `0.45` | `zh` (`β=0.18`) | `0.919` | `0.979` | `0.989` | **`0.961`** | **`+0.051`** |
| → **Russian (`ru`)** | `aya_v3_sibuk28` | `18-32` | `0.085` | `0.22` | `0.25` | `1.30` | `0.40` | `uk` (`β=0.28`) | `0.986` | `0.988` | `0.992` | **`0.989`** | **`+0.061`** |
| **3-Target Average** | — | — | — | — | — | — | — | — | `0.954` | `0.984` | `0.989` | **`0.975`** | **`+0.077`** |

All 3 configs use `--loop-backoff` and 8-gram `--anti-loop`. Mean LSS by source pool (`HIGH` vs `LOW`): `de` (`0.970` vs `0.981`), `ja` (`0.968` vs `0.954`), `ru` (`0.988` vs `0.989`).

---

## Per-Pair `k=70` Breakdown (Sorted by LSS)

### → German (`de`) — Final LSS: **`0.976`** (`LFS 0.957` · `OR 0.984` · `LQ 0.987` · `aya_t1v3_strong`)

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

### → Japanese (`ja`) — Final LSS: **`0.961`** (`LFS 0.919` · `OR 0.979` · `LQ 0.989` · `aya_v3_a090_sibzh18`)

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

### → Russian (`ru`) — Final LSS: **`0.989`** (`LFS 0.986` · `OR 0.988` · `LQ 0.992` · `aya_v3_sibuk28`)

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
