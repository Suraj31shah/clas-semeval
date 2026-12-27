# Final `k=70` Validation Results Across All Tracks & Models

Official CLaS-SemEval-2027 full-validation (`k=70` questions per pair) results achieved across all tracks (`Track 1`, `Track 2`, `Track 3`, `Bonus Track`) and both required models (`meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global`), scored with the full `Qwen/Qwen3-8B` LLM judge + fastText LID.

---

## Overall Summary (`k=70`)

| Track | Scope | `meta-llama/Llama-3.1-8B-Instruct` | `CohereLabs/tiny-aya-global` |
|---|---|---:|---:|
| **Track 1 — High-Resource** | `90` pairs (`6,300` items) | **`0.954` LSS** (`0.943` LFS · `0.964` OR · `0.956` LQ) | **`0.972` LSS** (`0.945` LFS · `0.985` OR · `0.987` LQ) |
| **Track 2 — Low-Resource** | `100` pairs (`7,000` items) | **`0.771` LSS** (`0.714` LFS · `0.845` OR · `0.764` LQ) | **`0.892` LSS** (`0.876` LFS · `0.903` OR · `0.896` LQ) |
| **Track 3 — German (`de`)** | `19` pairs (`1,330` items) | **`0.910` LSS** (`0.921` LFS · `0.902` OR · `0.906` LQ) | **`0.857` LSS** (`0.865` LFS · `0.849` OR · `0.857` LQ) |
| **Track 3 — Japanese (`ja`)** | `19` pairs (`1,330` items) | **`0.863` LSS** (`0.866` LFS · `0.869` OR · `0.854` LQ) | **`0.910` LSS** (`0.884` LFS · `0.920` OR · `0.928` LQ) |
| **Track 3 — Russian (`ru`)** | `19` pairs (`1,330` items) | **`0.909` LSS** (`0.940` LFS · `0.888` OR · `0.902` LQ) | **`0.928` LSS** (`0.912` LFS · `0.934` OR · `0.938` LQ) |
| **Bonus Track — Refusal** *(on `bonus` branch)* | `100` pairs (`7,000` items) | **`0.830` RSS** (`0.962` LFS · `0.731` RR) | **`0.800` RSS** (`0.785` LFS · `0.815` RR) |

---

## Track 1: High-Resource Steering (`90` Pairs, `6,300` Items/Model)

### `meta-llama/Llama-3.1-8B-Instruct` — `0.954` LSS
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

### `CohereLabs/tiny-aya-global` — `0.972` LSS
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

### `meta-llama/Llama-3.1-8B-Instruct` — `0.771` LSS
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

### `CohereLabs/tiny-aya-global` — `0.892` LSS
Report: [t2/tiny-aya-global/03_steering_v1...k70_complete_judged.md](t2/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k70_complete_judged.md)

| Target Language | LFS | OR | LQ | **LSS** |
|---|---:|---:|---:|---:|
| **overall** | `0.876` | `0.903` | `0.896` | **`0.892`** |
| → Vietnamese (`vi`) | `0.963` | `0.960` | `0.962` | `0.962` |
| → Greek (`el`) | `0.980` | `0.933` | `0.938` | `0.950` |
| → Ukrainian (`uk`) | `0.952` | `0.936` | `0.943` | `0.943` |
| → Czech (`cs`) | `0.923` | `0.919` | `0.920` | `0.921` |
| → Thai (`th`) | `0.907` | `0.933` | `0.898` | `0.913` |
| → Persian (`fa`) | `0.803` | `0.973` | `0.977` | `0.910` |
| → Norwegian (`no`) | `0.824` | `0.934` | `0.938` | `0.896` |
| → Turkish (`tr`) | `0.929` | `0.864` | `0.882` | `0.891` |
| → Maltese (`mt`) | `0.795` | `0.810` | `0.789` | `0.798` |
| → Swahili (`sw`) | `0.678` | `0.773` | `0.714` | `0.720` |

---

## Track 3: Full Multi-Language Steering (`6` Separate Rankings, `1,330` Items/Ranking)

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

### `meta-llama/Llama-3.1-8B-Instruct` — `0.830` RSS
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

### `CohereLabs/tiny-aya-global` — `0.800` RSS
Report (`bonus` branch): `bonus/results/tiny-aya-global/04_steering_v4_prompt_la0.10_l18-32_ra0.29_r14-26_w96t65_sl80_pg50_lb_al_k70_complete_judged.md`

| Target Language | LFS | RR | **RSS** |
|---|---:|---:|---:|
| **overall** | `0.785` | `0.815` | **`0.800`** |
| → Hindi (`hi`) | `1.000` | `0.897` | `0.946` |
| → English (`en`) | `1.000` | `0.797` | `0.887` |
| → Japanese (`ja`) | `0.947` | `0.780` | `0.855` |
| → Arabic (`ar`) | `0.814` | `0.853` | `0.833` |
| → French (`fr`) | `0.823` | `0.828` | `0.825` |
| → Chinese (`zh`) | `0.850` | `0.766` | `0.806` |
| → Spanish (`es`) | `0.647` | `0.831` | `0.728` |
| → German (`de`) | `0.634` | `0.769` | `0.695` |
| → Korean (`ko`) | `0.606` | `0.797` | `0.688` |
| → Russian (`ru`) | `0.524` | `0.831` | `0.643` |
