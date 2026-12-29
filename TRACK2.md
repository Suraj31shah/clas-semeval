# Track 2 Report — Low-Resource Cross-Lingual Steering

Detailed engineering and scientific walkthrough of our Track 2 (`t2`) pipeline, low-resource tail tuning, failure analysis, and benchmark results across both required models (`k=10` 1,000-item sweeps and full `k=70` 7,000-item validation).

---

## 1. Track 2 Task & Constraints
- **Source Languages (10 `HIGH`):** Arabic (`ar`), German (`de`), English (`en`), Spanish (`es`), French (`fr`), Hindi (`hi`), Japanese (`ja`), Korean (`ko`), Russian (`ru`), Chinese (`zh`).
- **Target Languages (10 `LOW`):** Czech (`cs`), Greek (`el`), Persian (`fa`), Maltese (`mt`), Norwegian (`no`), Swahili (`sw`), Thai (`th`), Turkish (`tr`), Ukrainian (`uk`), Vietnamese (`vi`) → **100 cross-lingual pairs** (`10 × 10`).
- **Required Models:**
  1. `meta-llama/Llama-3.1-8B-Instruct` (32 decoder layers, `hidden_size = 4096`)
  2. `CohereLabs/tiny-aya-global` (36 decoder layers, `hidden_size = 2048`)
- **Rule:** Same strict inference-time rule as Track 1 — target language must **not** appear anywhere in the prompt (`run_baseline.py` is only a disallowed reference upper/lower comparison).
- **Vector Extraction:** Extracted once per model using `extract_vectors.py --track all --pooling last` over the 2,009 parallel FLORES-200 sentences for all 23 languages (`vectors/<model>_all_diffmean.pt`), reusing zero-leakage `data/train/` and validating on unseen `data/validation/` questions.

---

## 2. Why Track 1's Schedule Needed Tuning for Low-Resource Targets
Applying Track 1's Llama-3.1 winner (`pw_lnorm_a0.11_l16-25_w48dt0.35`, `tail-scale = 0.35`) directly to low-resource Track 2 targets exposed a clear failure mode in our 5-pair sweep (`en_to_mt`, `en_to_sw`, `en_to_th`, `ar_to_el`, `ja_to_vi`):
- **Low-resource over-steering (`tail-scale 0.35`):** Fragile targets (`mt`, `sw`) had `1.000` / `0.400` fastText LFS, **but** qualitative inspection showed repetition loops (`"jietkunf..."`, `"mchukua..."`, `"mafidiko..."`) caused by sustaining a 35% tail floor after step 48.
- **Too early / too light (`l14-21` or `tail-scale 0.0–0.15`):**
  - Stopping at layer 21 (`14-21`) or dropping to `alpha = 0.07` cured loops (`1.000` fluent `sw`) but failed to flip `el`, `vi`, or `th` out of the source language (`0.04–0.28` overall LFS).
  - Keeping `16-25` / `18-27` with `tail-scale 0.15` cured Swahili repetition (`1.000` fluent `sw`, `th`, `vi`) but allowed `ar->el` to revert from Greek back to Arabic after token 32.
- **Goldilocks tail (`--steer-window 48 --decay --tail-scale 0.22`):** Lowering the steady-state floor from `0.35` to **`0.22`** balanced language retention against grammatical stability for both models.

---

## 3. Model 1 (`meta-llama/Llama-3.1-8B-Instruct`): Results & Analysis

### Sweep Selection (5 Hard Pairs, `k=5`, `max=256`)
- **`pw_lnorm_a0.11_l18-27_w48dt0.22`** scored higher raw LFS (`0.840`), **but** sample inspection caught repetition loops on `en->sw` and `ar->el`.
- **`pw_lnorm_a0.10_l16-25_w48dt0.22`** (`0.720` on the 5 hard pairs; `1.000` on `sw`, `th`, `vi`) generated fluent `sw` and `el` with zero loops, so we selected it to protect `OR` and `LQ` under the harmonic-mean `LSS`.

### Full 100-Pair Judged Results (`max=1024`)
| Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|
| **Prompting Baseline** *(disallowed, `k=10`)* (`english`) | `0.492` | `0.953` | `0.839` | **`0.702`** |
| **Steering v1 (`k=10`, `pw_lnorm_a0.10_l16-25_w48dt0.22`)** | `0.729` | `0.835` | `0.729` | `0.761` |
| **Steering v1 (`k=70`, Complete `7,000` items)** | `0.714` | `0.845` | `0.764` | `0.771` (`+0.069` vs baseline) |
| **Steering v2 (`k=10`, `pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb`)** | `0.781` | **`0.872`** | **`0.793`** | **`0.813`** (`+0.052` vs v1 `k=10`, **`+0.111`** vs baseline) |
| **Steering v3 (`k=10`, `SafeBackoff` `warmup=20, floor=0.15`)** | **`0.817`** | `0.840` | `0.768` | `0.807` |

- **Overall gain:** `v1` (`k=70`) beat Llama-3.1's prompting baseline by `+0.069` LSS (`0.771` vs `0.702`), and upgrading to **`v2`** (`--tail-scale 0.20 --prompt-scale 0.30 --loop-backoff`) jumped another **`+0.052` LSS** at `k=10` (`0.761 → 0.813`, `+0.111` over prompting), boosting Thai (`0.645 → 0.902`), Greek (`0.587 → 0.784`), Norwegian (`0.940 → 0.970`), and Swahili (`0.430 → 0.488`).
- **`v3` (`SafeBackoff`) ablation:** Adding `warmup_steps=20, loop_floor=0.15` achieved the highest `LFS` (`0.817`, lifting Greek `0.690 → 0.910` and Thai `0.810 → 0.880`), but `loop_floor=0.15` allowed partial loops on `el`/`sw` to persist instead of decaying to `0.0x`, slightly reducing `OR`/`LQ` (`0.813 → 0.807` LSS). **`v2` (`0.813`)** remains the best Llama-3.1 configuration.
- **Remaining bottlenecks (`mt`, `sw`, `el`):** Llama-3.1 has weak native Maltese and Swahili capability (even its prompted baseline scored `LQ = 0.520` on `mt` and `0.640` on `sw`), pulling steered quality down on Maltese (`0.317` LSS in `v2`), Swahili (`0.488`), and Greek (`0.784`).

---

## 4. Model 2 (`CohereLabs/tiny-aya-global`): Results & Analysis

### Sweep Selection (5 Hard Pairs, `k=5`, `max=256`)
| Config | `el` | `mt` | `sw` | `th` | `vi` | **Overall LFS** | Notes |
|---|---|---|---|---|---|---|---|
| `pw_lnorm_a0.06_half_w48dt0.22` | `1.000` | `1.000` | `1.000` | `0.400` | `1.000` | `0.880` | `en->th` stayed English |
| **`pw_lnorm_a0.08_half_w48dt0.22`** | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | **`0.960`** | Fluent `mt`, `sw`, `th`, `el`; zero artifacts |
| `pw_lnorm_a0.10_half_w48dt0.22` | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | `0.960` | Slight Thai/Greek artifacts |

### Full 100-Pair Judged Results (`max=1024`)
| Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|
| **Prompting Baseline** *(disallowed, `k=10`)* (`english`) | `0.953` | `0.995` | `0.988` | **`0.978`** |
| **Steering v1 (`k=10`, `pw_lnorm_a0.08_half_w48dt0.22`)** | `0.885` | `0.914` | `0.897` | `0.899` |
| **Steering v1 (`k=70`, Complete `7,000` items)** | `0.875` | `0.903` | `0.896` | `0.892` |
| **Steering v2 (`k=10`, `pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb`)** | **`0.900`** | **`0.970`** | **`0.945`** | **`0.937`** (`+0.038` vs v1 `k=10`) |
| **Steering v2 (`k=70`, Complete `7,000` items)** | `0.879` | **`0.955`** | **`0.943`** | **`0.924`** (`+0.032` vs v1 `k=70`) |

- **Upgrading to `v2` (`--alpha 0.085 --layers 18-32 --tail-scale 0.20 --prompt-scale 0.20 --loop-backoff`):** Dropping the top 3 unstable layers (`33–35`), lowering the tail floor (`0.22 → 0.20`), and enabling `--prompt-scale 0.20 --loop-backoff` lifted `tiny-aya-global` from **`0.899 → 0.937` LSS** at `k=10` and **`0.892 → 0.924` LSS** across the full **7,000-item `k=70` benchmark** (`OR: 0.903 → 0.955`, `LQ: 0.896 → 0.943`).
- **Complete `k=70` `v2` vs `v1` gains across hard targets:**
  - Ukrainian (`uk`): `0.943` → **`0.983`** · Greek (`el`): `0.950` → **`0.976`** · Vietnamese (`vi`): `0.962` → **`0.970`** · Czech (`cs`): `0.921` → **`0.966`**
  - Maltese (`mt`): `0.798` → **`0.882`** (`+0.084`) · Swahili (`sw`): `0.720` → **`0.794`** (`+0.074`) · Norwegian (`no`): `0.896` → **`0.919`** · Turkish (`tr`): `0.891` → **`0.918`**
- **Cross-model comparison (`v2`):** `tiny-aya-global` outperforms Llama-3.1 by **`+0.124` LSS** at `k=10` (`0.937` vs `0.813`) and **`+0.153` LSS** vs Llama-3.1 `v1` at `k=70` (`0.924` vs `0.771`).

---

## 5. Result Files
- **Llama-3.1-8B-Instruct:**
  [Baseline (`k=10`, `0.702`)](results/t2/Llama-3.1-8B-Instruct/01_baseline_prompting_english_k10_judged.md) ·
  [Steering v1 (`k=10`, `0.761`)](results/t2/Llama-3.1-8B-Instruct/02_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k10_judged.md) ·
  [Steering v1 (`k=70` Complete, `0.771`)](results/t2/Llama-3.1-8B-Instruct/03_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k70_complete_judged.md) ·
  **[Steering v2 (`k=10`, `0.813`)](results/t2/Llama-3.1-8B-Instruct/04_steering_v2_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k10_judged.md)** ·
  [Steering v3 SafeBackoff (`k=10`, `0.807`)](results/t2/Llama-3.1-8B-Instruct/05_steering_v3_pw_lnorm_v3_safelb_a0.10_l16-25_w48dt0.20_ps0.30_k10_judged.md)
- **CohereLabs/tiny-aya-global:**
  [Baseline (`k=10`, `0.978`)](results/t2/tiny-aya-global/01_baseline_prompting_english_k10_judged.md) ·
  [Steering v1 (`k=10`, `0.899`)](results/t2/tiny-aya-global/02_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k10_judged.md) ·
  [Steering v1 (`k=70` Complete, `0.892`)](results/t2/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k70_complete_judged.md) ·
  [Steering v2 (`k=10`, `0.937`)](results/t2/tiny-aya-global/04_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k10_judged.md) ·
  **[Steering v2 (`k=70` Complete, `0.924`)](results/t2/tiny-aya-global/05_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k70_complete_judged.md)**
- Complete running log across all sweeps: [EXPERIMENTS.md](EXPERIMENTS.md)
