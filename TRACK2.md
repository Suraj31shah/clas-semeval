# Track 2 Report — Low-Resource Cross-Lingual Steering

Detailed engineering and scientific walkthrough of our Track 2 (`t2`) pipeline, low-resource tail tuning, failure analysis, and benchmark results across both required models (`k=10` validation benchmark: 100 cross-lingual pairs × 10 questions = 1,000 items per run).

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

### Full 100-Pair Judged Results (`k=10` & Complete `k=70`)

| Method                                                           | Scope                            | LFS         | OR          | LQ          | **LSS**     |
| ---------------------------------------------------------------- | -------------------------------- | ----------- | ----------- | ----------- | ----------- |
| **Prompting Baseline** _(disallowed)_ (`english`)                | `k=10` (`1,000` items)           | `0.492`     | `0.953`     | `0.839`     | **`0.702`** |
| **Steering v1 (`pw_lnorm_a0.10_l16-25_w48dt0.22`)**              | `k=10` (`1,000` items)           | `0.729`     | `0.835`     | `0.729`     | `0.761`     |
| **Steering v1 (`pw_lnorm_a0.10_l16-25_w48dt0.22`)**              | **`k=70` (`7,000` items)**       | `0.714`     | `0.845`     | `0.764`     | `0.771`     |
| **Steering v2 (`+ --prompt-scale 0.30 --loop-backoff, t=0.20`)** | `k=10` (`1,000` items)           | `0.781`     | **`0.872`** | `0.793`     | `0.813`     |
| **Steering v3 (`SafeBackoff: warmup=20, floor=0.15`)**           | `k=10` (`1,000` items)           | **`0.817`** | `0.840`     | `0.768`     | `0.807`     |
| **Steering v2 (`+ --prompt-scale 0.30 --loop-backoff, t=0.20`)** | **`k=70` (`7,000` items, Best)** | **`0.787`** | **`0.861`** | **`0.800`** | **`0.815`** |

- **Overall gain (`v2 k=70`):** Beat Llama-3.1's prompting baseline by **`+0.113` LSS** (`0.815` vs `0.702`) and **`v1 k=70`** by **`+0.044` LSS** (`0.771 → 0.815`, `LFS +0.073`, `OR +0.016`, `LQ +0.036`). Every part improved (`Part 1: 0.798→0.840`, `Part 2: 0.814→0.833`, `Part 3: 0.716→0.783`, `Part 4: 0.752→0.803`) and **all 10/10 targets improved**.
- **Top targets (`v2 k=70`):** Vietnamese (**`0.978`**), Czech (**`0.955`**), Norwegian (**`0.942`**), Ukrainian (**`0.893`**), Turkish (**`0.871`**), Thai (**`0.861`**, `+0.231` vs `v1`!), Greek (**`0.806`**, `+0.110` vs `v1`!), Persian (**`0.784`**).
- **Remaining bottlenecks (`v2 k=70`):** All 10 worst pairs out of 100 are `*_to_mt` (`ja→mt: 0.000`, `ko→mt: 0.177`, `en→mt: 0.212`), and **54% of all tail loops (`354/653`)** occur in **`mt` (`189/700`)** and **`sw` (`165/700`)**. `fa` stays flat across sources (`LFS ≈ 0.59–0.64`, `LQ = 0.946`).
- **Why `v3` (`SafeBackoff`) dropped slightly (`0.813→0.807` on `k=10`):** Highest `LFS` ever (`0.817`, `el: 0.690→0.910`, `th: 0.810→0.880`), but `loop_floor=0.15` + recovery kept `el` and `sw` looping instead of breaking cleanly to `0.0×`.

---

## 4. Model 2 (`CohereLabs/tiny-aya-global`): Results & Analysis

### Sweep Selection (5 Hard Pairs, `k=5`, `max=256`)

| Config                              | `el`    | `mt`    | `sw`    | `th`    | `vi`    | **Overall LFS** | Notes                                         |
| ----------------------------------- | ------- | ------- | ------- | ------- | ------- | --------------- | --------------------------------------------- |
| `pw_lnorm_a0.06_half_w48dt0.22`     | `1.000` | `1.000` | `1.000` | `0.400` | `1.000` | `0.880`         | `en->th` stayed English                       |
| **`pw_lnorm_a0.08_half_w48dt0.22`** | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | **`0.960`**     | Fluent `mt`, `sw`, `th`, `el`; zero artifacts |
| `pw_lnorm_a0.10_half_w48dt0.22`     | `1.000` | `1.000` | `1.000` | `1.000` | `0.800` | `0.960`         | Slight Thai/Greek artifacts                   |

### Full 100-Pair Judged Results (`k=10` & Complete `k=70`)

| Method                                                | Scope                            | LFS         | OR          | LQ          | **LSS**     |
| ----------------------------------------------------- | -------------------------------- | ----------- | ----------- | ----------- | ----------- |
| **Prompting Baseline** _(disallowed)_ (`english`)     | `k=10` (`1,000` items)           | `0.953`     | `0.995`     | `0.988`     | **`0.978`** |
| **Steering v1 (`pw_lnorm_a0.08_half_w48dt0.22`)**     | `k=10` (`1,000` items)           | `0.885`     | `0.914`     | `0.897`     | `0.899`     |
| **Steering v1 (`pw_lnorm_a0.08_half_w48dt0.22`)**     | **`k=70` (`7,000` items)**       | `0.875`     | `0.903`     | `0.896`     | `0.892`     |
| **Steering v2 (`a0.085_l18-32_w48dt0.20_ps0.20_lb`)** | `k=10` (`1,000` items)           | **`0.900`** | **`0.970`** | **`0.945`** | **`0.937`** |
| **Steering v2 (`a0.085_l18-32_w48dt0.20_ps0.20_lb`)** | **`k=70` (`7,000` items, Best)** | **`0.879`** | **`0.955`** | **`0.943`** | **`0.924`** |

- **Why `v2` jumped `+0.032` LSS on `k=70` (`0.892 → 0.924`):** Forensic audit of `v1` `Part 3` & `Part 4` (`3,500` items) showed almost zero wrong-script failures (`zh→mt: 0/70`, `ja→mt: 0/70`) but **57% pure token-0 loops (`zh→mt: 40/70`, `ja→sw: 37/70`, `zh→sw: 29/70`)** caused by steering final logit layers `33–35`. Cutting off `33–35` (`--layers 18-32`) + `--prompt-scale 0.20 --loop-backoff` jumped **`Part 3` from `0.792 → 0.891` (`+0.099`!)**, **`OR: 0.903 → 0.955`**, **`LQ: 0.896 → 0.943`**, lifting 9/10 targets (`mt: +0.084`, `sw: +0.074`, `cs: +0.045`, `uk: +0.040`).
- **Beat disallowed prompting baseline (`k=70`):** Ukrainian (**`0.983`** vs `0.942`) and Greek (**`0.976`** vs `0.956`).
- **Cross-model comparison (`v2 k=70`):** `tiny-aya-global` (**`0.924` LSS**) leads Llama-3.1 (**`0.815` LSS**) by **`+0.109`**, especially on Maltese (`0.882` vs `0.347`), Swahili (`0.794` vs `0.574`), Greek (`0.976` vs `0.806`), and Persian (`0.925` vs `0.784`).

---

## 5. Result Files

- **Llama-3.1-8B-Instruct:**
  - [Baseline (`k=10`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/Llama-3.1-8B-Instruct/01_baseline_prompting_english_k10_judged.md) · [Steering v1 (`k=10`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/Llama-3.1-8B-Instruct/02_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k10_judged.md) · [Steering v1 (`k=70`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/Llama-3.1-8B-Instruct/03_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k70_complete_judged.md) · [Steering v2 (`k=10`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/Llama-3.1-8B-Instruct/04_steering_v2_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k10_judged.md) · [Steering v3 (`k=10`, SafeBackoff)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/Llama-3.1-8B-Instruct/05_steering_v3_pw_lnorm_v3_safelb_a0.10_l16-25_w48dt0.20_ps0.30_k10_judged.md) · [Steering v2 (`k=70`, Best `0.815`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/Llama-3.1-8B-Instruct/06_steering_v2_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k70_complete_judged.md) ([scores.json](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/Llama-3.1-8B-Instruct/06_steering_v2_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k70_complete_scores.json))
- **tiny-aya-global:**
  - [Baseline (`k=10`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/tiny-aya-global/01_baseline_prompting_english_k10_judged.md) · [Steering v1 (`k=10`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/tiny-aya-global/02_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k10_judged.md) · [Steering v1 (`k=70`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k70_complete_judged.md) · [Steering v2 (`k=10`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/tiny-aya-global/04_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k10_judged.md) · [Steering v2 (`k=70`, Best `0.924`)](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/results/t2/tiny-aya-global/05_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k70_complete_judged.md)
- Complete running log across all sweeps: [EXPERIMENTS.md](file:///d:/CODE%20FODH/NLP%20CLAS%20TASK/clas-semeval/EXPERIMENTS.md)
