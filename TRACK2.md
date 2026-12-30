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
| Method | Scope | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| **Prompting Baseline** *(disallowed)* (`english`) | `k=10` (`1,000` items) | `0.492` | `0.953` | `0.839` | **`0.702`** |
| **Steering v1 (`pw_lnorm_a0.10_l16-25_w48dt0.22`)** | `k=10` (`1,000` items) | `0.729` | `0.835` | `0.729` | `0.761` |
| **Steering v1 (`pw_lnorm_a0.10_l16-25_w48dt0.22`)** | `k=70` (`7,000` items) | `0.714` | `0.845` | `0.764` | `0.771` (`+0.069` vs baseline) |
| **Steering v2 (`+ --prompt-scale 0.30 --loop-backoff, t=0.20`)** | `k=10` (`1,000` items) | `0.781` | `0.872` | `0.793` | `0.813` |
| **Steering v3 (`SafeBackoff: warmup=20, floor=0.15`)** | `k=10` (`1,000` items) | **`0.817`** | `0.840` | `0.768` | `0.807` |
| **Steering v2 (`+ --prompt-scale 0.30 --loop-backoff, t=0.20`)** | **`k=70` (`7,000` items, Best `k=70`)** | **`0.787`** | **`0.861`** | **`0.800`** | **`0.815`** (`+0.044` vs `v1 k=70`, **`+0.113`** vs baseline) |
| **Steering v4 (`+ --prefill-scale 1.35 --proj-gain 0.40 --anti-loop`)** | **`k=10` (`1,000` items, Best `k=10`)** | **`0.793`** | **`0.928`** | **`0.838`** | **`0.849`** (`+0.036` vs `v2 k=10`, **`+0.147`** vs baseline) |

- **Overall gain (`v2 k=70` & `v4 k=10`):** Upgrading from `v1` to `v2` (`--tail-scale 0.20 --prompt-scale 0.30 --loop-backoff`) lifted `k=70` by **`+0.044` LSS** (`0.771 → 0.815`, `LFS +0.073`, improving all 10/10 targets: `th +0.231`, `el +0.110`, `mt +0.067`, `sw +0.047`). Adding Track 1 `v5`'s `--prefill-scale 1.35 --proj-gain 0.40 --anti-loop` in **`v4`** jumped another **`+0.036` LSS** at `k=10` (`0.813 → 0.849`, `OR: 0.872 → 0.928`, `LQ: 0.793 → 0.838`; `sw: 0.488 → 0.663`, `el: 0.784 → 0.857`, `vi: 0.993`, `cs: 0.987`).
- **`v3` (`SafeBackoff`) ablation:** Adding `warmup_steps=20, loop_floor=0.15` achieved the highest single-run `LFS` (`0.817`, lifting Greek `0.690 → 0.910` and Thai `0.810 → 0.880`), but `loop_floor=0.15` allowed partial loops on `el`/`sw` to persist instead of decaying to `0.0x`, slightly reducing `OR`/`LQ` (`0.813 → 0.807` LSS).
- **Remaining bottlenecks (`v2 k=70` / `v4 k=10`):** All 10 worst pairs in `v2 k=70` are `*_to_mt` (`ja→mt: 0.000`, `mt = 0.347`), and Llama-3.1 has weak native Maltese/Swahili capability even under prompting (`LQ = 0.520` / `0.640`); Persian (`fa`) maintains high relevance/quality (`OR=0.955, LQ=0.925`) with `LFS = 0.510–0.591`.

---

## 4. Model 2 (`CohereLabs/tiny-aya-global`): Results & Analysis

### Sweep Selection (5 Hard Pairs, `k=5`, `max=256`)
| Config | `el` | `mt` | `sw` | `th` | `vi` | **Overall LFS** | Notes |
|---|---|---|---|---|---|---|---|
| `pw_lnorm_a0.06_half_w48dt0.22` | `1.000` | `1.000` | `1.000` | `0.400` | `1.000` | `0.880` | `en->th` stayed English |
| **`pw_lnorm_a0.08_half_w48dt0.22`** | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | **`0.960`** | Fluent `mt`, `sw`, `th`, `el`; zero artifacts |
| `pw_lnorm_a0.10_half_w48dt0.22` | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | `0.960` | Slight Thai/Greek artifacts |

### Full 100-Pair Judged Results (`max=1024`)
| Method | Scope | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| **Prompting Baseline** *(disallowed)* (`english`) | `k=10` (`1,000` items) | `0.953` | `0.995` | `0.988` | **`0.978`** |
| **Steering v1 (`pw_lnorm_a0.08_half_w48dt0.22`)** | `k=10` (`1,000` items) | `0.885` | `0.914` | `0.897` | `0.899` |
| **Steering v1 (`pw_lnorm_a0.08_half_w48dt0.22`)** | `k=70` (`7,000` items) | `0.875` | `0.903` | `0.896` | `0.892` |
| **Steering v2 (`pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb`)** | `k=10` (`1,000` items) | `0.900` | `0.970` | `0.945` | `0.937` (`+0.038` vs v1 `k=10`) |
| **Steering v2 (`pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb`)** | **`k=70` (`7,000` items, Best `k=70`)** | `0.879` | `0.955` | `0.943` | **`0.924`** (`+0.032` vs v1 `k=70`) |
| **Steering v3 (`+ pfs1.30 + pg0.40 + lb + al, ps0.25, t0.22`)** | **`k=10` (`1,000` items, Best `k=10`)** | **`0.918`** | **`0.982`** | **`0.969`** | **`0.955`** (`+0.018` vs v2 `k=10`) |

- **Why `v2` jumped `+0.032` LSS on `k=70` (`0.892 → 0.924`):** Forensic audit of `v1` `Part 3` & `Part 4` showed 57% pure token-0 loops caused by steering final logit layers `33–35`. Dropping layers `33–35` (`--layers 18-32`) + `--prompt-scale 0.20 --loop-backoff` jumped `Part 3` (`0.792 → 0.891`), lifting Ukrainian (`0.943 → 0.983`), Greek (`0.950 → 0.976`), Czech (`0.921 → 0.966`), Maltese (`0.798 → 0.882`), and Swahili (`0.720 → 0.794`).
- **Upgrading to `v3` (`k=10`: `0.937 → 0.955` LSS):** Adding `--prefill-scale 1.30 --proj-gain 0.40 --anti-loop` with `tail-scale 0.22 --prompt-scale 0.25` pushed `LFS` to `0.918`, `OR` to `0.982`, and `LQ` to `0.969` (`uk 0.997`, `fa 0.993`, `el 0.990`, `vi 0.988`, `cs 0.971`, `tr 0.967`, `mt 0.952`, `th 0.943`).
- **Cross-model comparison:** `tiny-aya-global` leads Llama-3.1 by **`+0.109` LSS** on `k=70` (`0.924` `v2` vs `0.815` `v2`) and **`+0.106` LSS** on `k=10` (`0.955` `v3` vs `0.849` `v4`).

---

## 5. Result Files
- **Llama-3.1-8B-Instruct:**
  [Baseline (`k=10`, `0.702`)](results/t2/Llama-3.1-8B-Instruct/01_baseline_prompting_english_k10_judged.md) ·
  [Steering v1 (`k=10`, `0.761`)](results/t2/Llama-3.1-8B-Instruct/02_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k10_judged.md) ·
  [Steering v1 (`k=70`, `0.771`)](results/t2/Llama-3.1-8B-Instruct/03_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k70_complete_judged.md) ·
  [Steering v2 (`k=10`, `0.813`)](results/t2/Llama-3.1-8B-Instruct/04_steering_v2_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k10_judged.md) ·
  [Steering v3 SafeBackoff (`k=10`, `0.807`)](results/t2/Llama-3.1-8B-Instruct/05_steering_v3_pw_lnorm_v3_safelb_a0.10_l16-25_w48dt0.20_ps0.30_k10_judged.md) ·
  **[Steering v2 (`k=70` Complete, `0.815`)](results/t2/Llama-3.1-8B-Instruct/06_steering_v2_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k70_complete_judged.md)** ([scores.json](results/t2/Llama-3.1-8B-Instruct/06_steering_v2_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k70_complete_scores.json)) ·
  **[Steering v4 (`k=10` Best, `0.849`)](results/t2/Llama-3.1-8B-Instruct/07_steering_v4_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_pfs1.35_pg0.40_lb_al_k10_judged.md)**
- **CohereLabs/tiny-aya-global:**
  [Baseline (`k=10`, `0.978`)](results/t2/tiny-aya-global/01_baseline_prompting_english_k10_judged.md) ·
  [Steering v1 (`k=10`, `0.899`)](results/t2/tiny-aya-global/02_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k10_judged.md) ·
  [Steering v1 (`k=70`, `0.892`)](results/t2/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k70_complete_judged.md) ·
  [Steering v2 (`k=10`, `0.937`)](results/t2/tiny-aya-global/04_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k10_judged.md) ·
  **[Steering v2 (`k=70` Complete, `0.924`)](results/t2/tiny-aya-global/05_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k70_complete_judged.md)** ·
  **[Steering v3 (`k=10` Best, `0.955`)](results/t2/tiny-aya-global/06_steering_v3_pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.30_pg0.40_lb_al_k10_judged.md)**
- Complete running log across all sweeps: [EXPERIMENTS.md](EXPERIMENTS.md)
