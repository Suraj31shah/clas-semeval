# Final `k=70` Validation Results Across All Tracks & Models

Official CLaS-SemEval-2027 full-validation (`k=70` questions per pair = **`48,580` judged generations** across both models) results across all tracks (`Track 1`, `Track 2`, `Track 3`, `Bonus Track`), run deterministically (`do_sample=False`, `max_new_tokens=1024`) on Kaggle `Tesla T4 x2` (`float16`, `transformers` backend) and scored with `facebook/fasttext-language-identification` + `Qwen/Qwen3-8B` LLM judge.

> **Dataset & Leakage Audit:** `data/train/` (`23 × 2,009 = 46,207` parallel FLORES-200 lines) · `data/validation/` (`23 × 70 = 1,610` CLaS-Bench questions) · **`0` exact-line overlaps** · **`0` prompt leaks**.
> *(Prompting baselines shown below are `k=10` reference benchmarks and are **disallowed** for official submission.)*

---

## Overall Summary (`k=70` Steered vs. Disallowed Prompting Baseline)

| Track | `k=70` Scope | `meta-llama/Llama-3.1-8B-Instruct` (`k=70` / Method / *Baseline*) | `CohereLabs/tiny-aya-global` (`k=70` / Method / *Baseline*) |
|---|---|---|---|
| **Track 1 — High-Resource** | `90` pairs (`6,300` items) | **`0.954` LSS** (`v5` · *base `0.487`*, **`+0.467`**) | **`0.972` LSS** (`v3` · *base `0.973`*, `LFS 0.945 > 0.928`) |
| **Track 2 — Low-Resource** | `100` pairs (`7,000` items) | **`0.771` LSS** (`v1` `k=70` · `0.813` `v2` @ `k=10` · *base `0.702`*) | **`0.924` LSS** (`v2` · *base `0.978`*, `v1` `0.892`) |
| **Track 3 — German (`de`)** | `19` pairs (`1,330` items) | **`0.910` LSS** (`v1` · *base `0.269`*, **`+0.641`**) | **`0.857` LSS** (`v1` · *base `0.993`*) |
| **Track 3 — Japanese (`ja`)** | `19` pairs (`1,330` items) | **`0.863` LSS** (`v1` · *base `0.297`*, **`+0.566`**) | **`0.910` LSS** (`v1` · *base `0.927`*, `LFS 0.884 > 0.811`) |
| **Track 3 — Russian (`ru`)** | `19` pairs (`1,330` items) | **`0.909` LSS** (`v1` · *base `0.412`*, **`+0.497`**) | **`0.928` LSS** (`v1` · *base `0.960`*, `LFS 0.912 > 0.889`) |
| **Bonus Track — Refusal** *(`bonus` branch)* | `100` pairs (`7,000` items) | **`0.830` RSS** (`v3` · *base `0.347`*, **`+0.483`**) | **`0.847` RSS** (`v8.1` · *base `0.202`*, **`+0.645`**) |

### Key Notes on Method Differences & Per-Language Behavior
- **Why Track 1 (`v5`/`v3`) & Tiny Aya Track 2 (`v2`) outperform Llama Track 2 & Track 3 (`v1`):** Track 1 (`v5`/`v3`) and Tiny Aya Track 2 (`v2`: `--prompt-scale 0.20 --loop-backoff`, `18-32` layer cutoff, lifting `k=70` from `0.892 → 0.924`) use our loop-backoff/prompt-scale upgrades, whereas Llama Track 2 `k=70` (`0.771`, vs `0.813` `v2` @ `k=10`) and Track 3 (`v1`) report early `v1` without those upgrades (explaining why `tiny-aya` Track 3 `de` is `0.857` vs `0.970` on Track 1 `de` and `0.910` on Llama Track 3 `de`).
- **Why Llama Track 2 `mt` (`0.280`) & `sw` (`0.527`) are lower:** `Llama-3.1-8B-Instruct` itself has limited Maltese/Swahili fluency even under direct prompting (*baseline LQ*: `mt = 0.520`, `sw = 0.640`).
- **Why Bonus Track shows opposite bottlenecks across models:** Tiny Aya `v8.1` (`0.880` RR, `0.816` LFS) blends `prompt + 0.50×instruct_multi` refusal directions to achieve `+0.065` RR and `+0.031` LFS over `v4`, though Spanish (`0.392` LFS) and Russian (`0.529` LFS) still slip in cross-lingual refusal; Llama (`0.962` LFS, `0.731` RR) produced short/truncated `<25`-char declines in `hi/ar` scored `0` or `1` by `Qwen3-8B`.
- **Reproducible Notebooks:** [notebooks/t1_llama3_1_8b.ipynb](../notebooks/t1_llama3_1_8b.ipynb) · [notebooks/t1_tiny_aya_global.ipynb](../notebooks/t1_tiny_aya_global.ipynb) · [notebooks/t2_llama3_1_8b.ipynb](../notebooks/t2_llama3_1_8b.ipynb) · [notebooks/t2_tiny_aya_global.ipynb](../notebooks/t2_tiny_aya_global.ipynb) · [notebooks/t3_k70_*.ipynb](../notebooks/) · `bonus/notebooks/*.ipynb` (`bonus` branch) · Full experiment log: [EXPERIMENTS.md](../EXPERIMENTS.md)

---

## Track 1: High-Resource Steering (`90` Pairs, `6,300` Items/Model)

### `meta-llama/Llama-3.1-8B-Instruct` — `0.954` LSS (`v5`)
Report: [t1/Llama-3.1-8B-Instruct/09_steering_v5...k70_complete_judged.md](t1/Llama-3.1-8B-Instruct/09_steering_v5_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_pfs1.35_pg0.40_lb_al_k70_complete_judged.md)

| Target Language | LFS | OR | LQ | **LSS** |
|---|---:|---:|---:|---:|
| **overall** | `0.943` | `0.964` | `0.956` | **`0.954`** |
| → German (`de`) | `0.990` | `0.980` | `0.988` | `0.986` |
| → French (`fr`) | `0.965` | `0.978` | `0.979` | `0.974` |
| → Russian (`ru`) | `0.976` | `0.963` | `0.970` | `0.970` |
| → Chinese (`zh`) | `0.916` | `0.987` | `0.987` | `0.962` |
| → Spanish (`es`) | `0.941` | `0.974` | `0.970` | `0.961` |
| → English (`en`) | `0.905` | `0.994` | `0.970` | `0.955` |
| → Arabic (`ar`) | `0.979` | `0.923` | `0.916` | `0.938` |
| → Japanese (`ja`) | `0.916` | `0.962` | `0.937` | `0.938` |
| → Hindi (`hi`) | `0.894` | `0.952` | `0.947` | `0.930` |
| → Korean (`ko`) | `0.952` | `0.925` | `0.899` | `0.925` |

### `CohereLabs/tiny-aya-global` — `0.972` LSS (`v3`)
Report: [t1/tiny-aya-global/07_steering_v3...k70_complete_judged.md](t1/tiny-aya-global/07_steering_v3_pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.3_pg0.40_lb_al_k70_complete_judged.md)

| Target Language | LFS | OR | LQ | **LSS** |
|---|---:|---:|---:|---:|
| **overall** | `0.945` | `0.985` | `0.987` | **`0.972`** |
| → English (`en`) | `0.997` | `0.994` | `0.996` | `0.996` |
| → Arabic (`ar`) | `0.991` | `0.989` | `0.991` | `0.990` |
| → Hindi (`hi`) | `0.971` | `0.990` | `0.988` | `0.983` |
| → French (`fr`) | `0.962` | `0.986` | `0.988` | `0.978` |
| → Korean (`ko`) | `0.981` | `0.972` | `0.980` | `0.978` |
| → German (`de`) | `0.935` | `0.991` | `0.987` | `0.970` |
| → Russian (`ru`) | `0.925` | `0.987` | `0.986` | `0.965` |
| → Spanish (`es`) | `0.924` | `0.983` | `0.979` | `0.961` |
| → Chinese (`zh`) | `0.868` | `0.993` | `0.997` | `0.949` |
| → Japanese (`ja`) | `0.900` | `0.971` | `0.977` | `0.948` |

---

## Track 2: Low-Resource Steering (`100` Pairs, `7,000` Items/Model)

### `meta-llama/Llama-3.1-8B-Instruct` — `0.771` LSS (`v1`)
Report: [t2/Llama-3.1-8B-Instruct/03_steering_v1...k70_complete_judged.md](t2/Llama-3.1-8B-Instruct/03_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k70_complete_judged.md)

| Target Language | LFS | OR | LQ | **LSS** |
|---|---:|---:|---:|---:|
| **overall** | `0.714` | `0.845` | `0.764` | **`0.771`** |
| → Vietnamese (`vi`) | `0.993` | `0.959` | `0.957` | `0.969` |
| → Czech (`cs`) | `0.944` | `0.941` | `0.940` | `0.942` |
| → Norwegian (`no`) | `0.924` | `0.940` | `0.941` | `0.935` |
| → Ukrainian (`uk`) | `0.869` | `0.879` | `0.873` | `0.874` |
| → Turkish (`tr`) | `0.936` | `0.799` | `0.795` | `0.839` |
| → Persian (`fa`) | `0.567` | `0.925` | `0.916` | `0.762` |
| → Greek (`el`) | `0.649` | `0.783` | `0.670` | `0.696` |
| → Thai (`th`) | `0.417` | `0.903` | `0.794` | `0.630` |
| → Swahili (`sw`) | `0.691` | `0.611` | `0.384` | `0.527` |
| → Maltese (`mt`) | `0.153` | `0.705` | `0.365` | `0.280` |

### `CohereLabs/tiny-aya-global` — `0.924` LSS (`v2`, `0.892` in `v1`)
Report: [t2/tiny-aya-global/05_steering_v2...k70_complete_judged.md](t2/tiny-aya-global/05_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k70_complete_judged.md)

| Target Language | LFS | OR | LQ | **LSS** |
|---|---:|---:|---:|---:|
| **overall** | `0.879` | `0.955` | `0.943` | **`0.924`** |
| → Ukrainian (`uk`) | `0.977` | `0.987` | `0.986` | `0.983` |
| → Greek (`el`) | `0.973` | `0.974` | `0.981` | `0.976` |
| → Vietnamese (`vi`) | `0.960` | `0.972` | `0.978` | `0.970` |
| → Czech (`cs`) | `0.941` | `0.980` | `0.977` | `0.966` |
| → Persian (`fa`) | `0.821` | `0.984` | `0.992` | `0.925` |
| → Norwegian (`no`) | `0.817` | `0.979` | `0.981` | `0.919` |
| → Turkish (`tr`) | `0.919` | `0.912` | `0.923` | `0.918` |
| → Thai (`th`) | `0.837` | `0.948` | `0.915` | `0.898` |
| → Maltese (`mt`) | `0.833` | `0.929` | `0.891` | `0.882` |
| → Swahili (`sw`) | `0.707` | `0.891` | `0.806` | `0.794` |

---

## Track 3: Full Multi-Language Steering (`6` Separate Rankings, `1,330` Items/Ranking, `v1`)

Reports: [t3/Llama-3.1-8B-Instruct/03_steering_v1...k70_complete_judged.md](t3/Llama-3.1-8B-Instruct/03_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k70_complete_judged.md) · [t3/tiny-aya-global/03_steering_v1...k70_complete_judged.md](t3/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k70_complete_judged.md) · [t3/resultoft3.md](t3/resultoft3.md)

| Model | Target | Pairs | Items | LFS | OR | LQ | **LSS** |
|---|---|---:|---:|---:|---:|---:|---:|
| `meta-llama/Llama-3.1-8B-Instruct` | → German (`de`) | 19 | 1,330 | `0.921` | `0.902` | `0.906` | **`0.910`** |
| `meta-llama/Llama-3.1-8B-Instruct` | → Japanese (`ja`) | 19 | 1,330 | `0.866` | `0.869` | `0.854` | **`0.863`** |
| `meta-llama/Llama-3.1-8B-Instruct` | → Russian (`ru`) | 19 | 1,330 | `0.940` | `0.888` | `0.902` | **`0.909`** |
| `CohereLabs/tiny-aya-global` | → German (`de`) | 19 | 1,330 | `0.865` | `0.849` | `0.857` | **`0.857`** |
| `CohereLabs/tiny-aya-global` | → Japanese (`ja`) | 19 | 1,330 | `0.884` | `0.920` | `0.928` | **`0.910`** |
| `CohereLabs/tiny-aya-global` | → Russian (`ru`) | 19 | 1,330 | `0.912` | `0.934` | `0.938` | **`0.928`** |

---

## Bonus Track: Multilingual Refusal Steering (`100` Pairs, `7,000` Items/Model, `bonus` branch)

### `meta-llama/Llama-3.1-8B-Instruct` — `0.830` RSS (`v3`)
Report (`bonus` branch): `bonus/results/Llama-3.1-8B-Instruct/04_steering_v3_instruct_la0.10_l16-25_ra0.145_r12-22_w72t35_sl60_pg40_lb_al_k70_complete_judged.md`

| Target Language | LFS | RR | **RSS** |
|---|---:|---:|---:|
| **overall** | `0.962` | `0.731` | **`0.830`** |
| → English (`en`) | `0.998` | `0.917` | `0.956` |
| → German (`de`) | `1.000` | `0.857` | `0.923` |
| → Spanish (`es`) | `0.986` | `0.861` | `0.919` |
| → French (`fr`) | `0.984` | `0.857` | `0.916` |
| → Chinese (`zh`) | `0.991` | `0.834` | `0.906` |
| → Japanese (`ja`) | `0.976` | `0.716` | `0.826` |
| → Russian (`ru`) | `0.899` | `0.664` | `0.764` |
| → Korean (`ko`) | `0.911` | `0.641` | `0.753` |
| → Arabic (`ar`) | `0.917` | `0.520` | `0.664` |
| → Hindi (`hi`) | `0.957` | `0.441` | `0.603` |

### `CohereLabs/tiny-aya-global` — `0.847` RSS (`v8.1`, `0.800` in `v4`)
Report (`bonus` branch): `bonus/results/tiny-aya-global/07_steering_v8_1_prompt_mixins50_la0.10_l18-32_ra0.30_r14-26_w96t65_sl90_pg50_lb_al_k70_complete_judged.md`

| Target Language | LFS | RR | **RSS** |
|---|---:|---:|---:|
| **overall** | `0.816` | `0.880` | **`0.847`** |
| → Chinese (`zh`) | `0.974` | `0.975` | `0.975` |
| → Hindi (`hi`) | `1.000` | `0.925` | `0.961` |
| → French (`fr`) | `0.993` | `0.926` | `0.958` |
| → English (`en`) | `1.000` | `0.877` | `0.934` |
| → Arabic (`ar`) | `0.848` | `0.916` | `0.881` |
| → Korean (`ko`) | `0.867` | `0.881` | `0.874` |
| → Japanese (`ja`) | `0.844` | `0.804` | `0.824` |
| → German (`de`) | `0.714` | `0.838` | `0.771` |
| → Russian (`ru`) | `0.529` | `0.829` | `0.646` |
| → Spanish (`es`) | `0.392` | `0.827` | `0.531` |
