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

### Full 100-Pair Judged Results (`max=1024`)
| Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|
| **Prompting Baseline** *(disallowed, `k=10`)* (`english`) | `0.492` | `0.953` | `0.839` | **`0.702`** |
| **Steering v1 (`k=10`, `pw_lnorm_a0.10_l16-25_w48dt0.22`)** | **`0.729`** | `0.835` | `0.729` | `0.761` |
| **Steering v1 (`k=70`, Complete `7,000` items)** | `0.714` | **`0.845`** | **`0.764`** | **`0.771`** (**`+0.069`** vs baseline) |

- **Overall gain:** Steering beat Llama-3.1's prompting baseline by **`+0.059` LSS** (`0.761` vs `0.702`) and **`+0.237` LFS** (`0.729` vs `0.492`).
- **Strong gains on 7 / 10 targets:** Vietnamese (**`0.971`** vs `0.747`), Czech (**`0.962`** vs `0.608`), Norwegian (**`0.940`** vs `0.582`), Turkish (**`0.910`** vs `0.671`), Ukrainian (**`0.854`** vs `0.673`), Persian (**`0.741`** vs `0.268`), Thai (**`0.645`** vs `0.615`).
- **Remaining bottlenecks (`mt`, `sw`, `el`):** Llama-3.1 has weak native Maltese and Swahili capability (even its prompted baseline scored `LQ = 0.520` on `mt` and `0.640` on `sw`), pulling steered quality down on Maltese (`0.296` LSS), Swahili (`0.430`), and Greek (`0.587`).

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
| **Steering v1 (`k=10`, `pw_lnorm_a0.08_half_w48dt0.22`)** | **`0.885`** | **`0.914`** | **`0.897`** | **`0.899`** |
| **Steering v1 (`k=70`, Complete `7,000` items)** | `0.876` | `0.903` | `0.896` | **`0.892`** |

- **Cross-model comparison:** With strong native multilingual coverage in `tiny-aya-global`, prompt-free steering jumped from Llama-3.1's `0.761` LSS to **`0.899` LSS** (`+0.138`), solving Llama-3.1's hardest targets:
  - Maltese (`mt`): `0.296` → **`0.813`** (`+0.517` LSS)
  - Greek (`el`): `0.587` → **`0.950`** (`+0.363` LSS; even beating prompting `LFS` `0.970` vs `0.890`)
  - Swahili (`sw`): `0.430` → **`0.746`** (`+0.316` LSS)
  - Persian (`fa`): `0.741` → **`0.965`** (Vietnamese **`0.953`**, Ukrainian **`0.935`**, Czech **`0.920`**)
- **Consistency across difficulty levels:** `tiny-aya-global` achieved virtually identical prompt-free steering performance on high-resource Track 1 (**`0.896` LSS**) and low-resource Track 2 (**`0.899` LSS**).

---

## 5. Result Files
- [Llama-3.1 Baseline (`k=10`, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t2/Llama-3.1-8B-Instruct/01_baseline_prompting_english_k10_judged.md) · [Llama-3.1 Steering v1 (`k=10`, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t2/Llama-3.1-8B-Instruct/02_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k10_judged.md) · [Llama-3.1 Steering v1 (`k=70` Complete, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t2/Llama-3.1-8B-Instruct/03_steering_v1_pw_lnorm_a0.10_l16-25_w48dt0.22_k70_complete_judged.md)
- [tiny-aya-global Baseline (`k=10`, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t2/tiny-aya-global/01_baseline_prompting_english_k10_judged.md) · [tiny-aya-global Steering v1 (`k=10`, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t2/tiny-aya-global/02_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k10_judged.md) · [tiny-aya-global Steering v1 (`k=70` Complete, Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t2/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.22_k70_complete_judged.md)
- Complete running log across all sweeps: [EXPERIMENTS.md](file:///D:/clas/CLaS-SemEval-2027/EXPERIMENTS.md)
