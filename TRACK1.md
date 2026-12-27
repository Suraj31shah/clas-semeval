# Track 1 Report — High-Resource Cross-Lingual Steering

Detailed engineering and scientific walkthrough of our Track 1 (`t1`) pipeline, design decisions, failure analyses, and benchmark gains across both required models (`k=10` validation benchmark: 90 cross-lingual pairs × 10 questions = 900 items per run).

---

## 1. Track 1 Task & Constraints
- **Languages (10):** Arabic (`ar`), German (`de`), English (`en`), Spanish (`es`), French (`fr`), Hindi (`hi`), Japanese (`ja`), Korean (`ko`), Russian (`ru`), Chinese (`zh`) → **90 cross-lingual pairs** (`10 × 9`, excluding self-pairs).
- **Required Models:**
  1. `meta-llama/Llama-3.1-8B-Instruct` (32 decoder layers, `hidden_size = 4096`)
  2. `CohereLabs/tiny-aya-global` (36 decoder layers, `hidden_size = 2048`)
- **Rule:** Target-language prompting (`"Respond in X."`) is **not permitted** as the submission method. Inputs must be raw source-language questions, with output language controlled via inference-time internal interventions.
- **Evaluation (`evaluate.py`):** Harmonic mean **LSS** of:
  - **LFS** (Language Forcing Success via `facebook/fasttext-language-identification` + CJK script fallback, min confidence `0.9`)
  - **OR** (Output Relevance via `Qwen/Qwen3-8B` judge, `{0, 1, 2}` normalized to `[0, 1]`)
  - **LQ** (Language Quality via `Qwen/Qwen3-8B` judge, `{0, 1, 2}` normalized to `[0, 1]`)

---

## 2. Data & Zero-Leakage Verification
- **Training set (`data/train/`):** 2,009 parallel FLORES-200 sentences per language (`dev + devtest`) used solely by `extract_vectors.py` to identify language directions.
- **Validation set (`data/validation/`):** 70 parallel CLaS-Bench open-ended questions per language used solely for inference and scoring.
- **Leakage Audit:**
  - Verified **0 exact-line overlaps** between `data/train/` and `data/validation/` across all 23 languages.
  - Verified generated JSON `input` fields contain only the model's official chat template wrapping the raw `original_prompt` (no target-language prompt leakage).

---

## 3. Pipeline & Engineering Architecture
1. **Offline Activation Extraction (`extract_vectors.py`):**
   - Runs forward passes over the 2,009 FLORES-200 sentences per language and hooks every decoder layer.
   - Pools the **last token** hidden state on CPU in `float64` (avoiding VRAM spikes and fp16 accumulation drift) to compute per-language means $\mu_{\text{lang}}^{(l)}$ and one-vs-rest vectors $v_t^{(l)} = \mu_t^{(l)} - \text{mean}_{s \neq t}(\mu_s^{(l)})$.
   - Because FLORES-200 is parallel, subtracting language means cancels semantic/topic variance and isolates pure language representation.
2. **Inference-Time Steering (`run_steering.py`):**
   - Registers PyTorch forward hooks on a target band of decoder layers during deterministic generation (`do_sample=False`, `max_new_tokens=1024`).
   - On prefill (`seq_len > 1`), steers **only the last prompt token** (the assistant turn boundary) so early/prompt representations of the user's question are not distorted.
   - On decoding steps (`seq_len == 1`), adds the scaled steering vector with configurable layer normalization and token decay.
3. **Kaggle / Hardware Compatibility (`clas/hf_utils.py`, `clas/io_utils.py`, `evaluate.py`):**
   - Kaggle's Python `3.13.16` + `torch 2.11.0+cu130` runtime does not support `vllm==0.10.1` (`Requires-Python <3.13`) or `fasttext-wheel` builds, and `Tesla T4 x2` lacks native `bfloat16` support in `vllm`.
   - Added `--dtype auto` (resolving to `float16` on pre-Ampere GPUs and `bfloat16` on A100/H100) and automatic `transformers` backend fallback (`--backend auto`), stripped `token_type_ids` before `model.generate()` for `CohereLabs/tiny-aya-global`, used `fasttext-predict` for Python 3.13 LID, and ran `Qwen/Qwen3-8B` judging at `--batch-size 4` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

---

## 4. Model 1 (`meta-llama/Llama-3.1-8B-Instruct`): Method Progression & Why Each Change Worked

### Summary Table (All 90 Pairs, `k=10`)
| Iteration | Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| **Prompting Baseline** *(disallowed)* | `run_baseline.py --instruction english` | `0.244` | `0.995` | `0.935` | **`0.487`** |
| **Steering v1** | `ovr_norm_a2_l16-31` (`--mode ovr --alpha 2.0 --layers 16-31 --normalize`) | `0.429` | — | — | — |
| **Steering v2** | `pw_raw_a0.18_l16-25_w48d` (`--mode pairwise --alpha 0.18 --layers 16-25 --steer-window 48 --decay`) | `0.779` | — | — | — |
| **Steering v3 (`k=10`)** | `pw_lnorm_a0.11_l16-25_w48dt0.35` (`+ --match-layer-norm --tail-scale 0.35`) | `0.891` | `0.880` | `0.854` | `0.875` |
| **Steering v3 (Full `k=70`)** | `pw_lnorm_a0.11_l16-25_w48dt0.35` across all 6,300 items (`3 × 30`-pair split) | `0.915` | `0.879` | `0.862` | `0.885` |
| **Steering v4 (`k=10`)** | `pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb` (`+ --prompt-scale 0.30 --loop-backoff`) | `0.926` | `0.952` | `0.940` | `0.939` |
| **Steering v4 (Full `k=70`)** | `pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb` across all 6,300 items (`3 × 30`-pair split) | `0.926` | `0.935` | `0.925` | `0.929` |
| **Steering v5 (`k=10`)** | `pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_pfs1.35_pg0.40_lb_al` (`+ --prefill-scale 1.35 --proj-gain 0.40 --anti-loop`) | `0.933` | **`0.978`** | **`0.973`** | **`0.961`** |
| **Steering v5 (Full `k=70`, Best)** | `pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_pfs1.35_pg0.40_lb_al` across all 6,300 items (`3 × 30`-pair split) | **`0.943`** | `0.964` | `0.956` | **`0.954`** |

### Why Each Step Improved Results
1. **Why the Prompting Baseline Scored Low (`0.487` LSS):**
   Although Llama-3.1 answered coherently (`OR = 0.995`, `LQ = 0.935`), it frequently ignored `"Respond in <Target>."` and answered in the source language (`LFS = 0.244`; `0.000` when steered into English), collapsing the harmonic mean `LSS` to `0.487`.
2. **Why Steering v1 (`ovr_norm_a2_l16-31`, `0.429` LFS) Failed on `hi`, `es`, `fr`, `de`:**
   Inspecting `vectors/Llama-3.1-8B-Instruct_t1_diffmean.pt` showed residual stream norms grow from `~9` (L16) → `~26` (L24) → `~90` (L31), and DiffMean norms grow proportionally (`~2.4` → `~14` → `~80`). Unit-normalizing (`--normalize`) flattened every layer to `2.0` (~40× too weak at L31). Because `es/fr/de` also share `0.33–0.48` cosine similarity with `en` in layers 20 and 31, weak `ovr` pushes fell back to English or source (`hi: 0.000`, `es: 0.011`, `fr: 0.011`).
3. **Why Naive Unnormalized Scaling (`alpha = 0.5 / 1.0`, layers `16–31`) Collapsed (`0.000–0.200` LFS):**
   Removing `--normalize` with `alpha = 0.5–1.0` across 12–16 layers added 10–20× too much perturbation cumulatively, pushing the residual stream off the grammatical manifold into infinite token loops (`"ज ज ज..."`, `"Los Los Los..."`).
4. **Why Steering v2 (`pw_raw_a0.18_l16-25_w48d`, `0.779` LFS) Broke Through:**
   Three changes fixed both under-steering and collapse:
   - **Pairwise (`means[tgt] - means[src]`):** Actively subtracts the source language direction while adding the target direction (lifting 5-pair sweep LFS from `0.40–0.52` under `ovr` to `0.960`).
   - **Stopping at layer 25 (`--layers 16-25`):** Steers language selection in middle-late layers while leaving layers `26–31` untouched to decode fluent grammar.
   - **48-token decay (`--steer-window 48 --decay`):** Locks the target language early without accumulating into mid-answer repetition (`256`-token outputs stayed fluent).
5. **Why Steering v3 (`pw_lnorm_a0.11_l16-25_w48dt0.35`, `0.875` LSS) Jumped `+0.112` LFS:**
   Inspecting v2's failures uncovered two exact causes:
   - *Pairwise norm mismatch (`88 / 900` loops):* Distant language pairs had 26–43% larger `||tgt - src||` norms at L24 (`ja->fr: 22.11`, `ja->es: 22.09`, `hi->es: 19.50` vs. `en->es: 15.50`), over-steering them. **`--match-layer-norm`** scales every pair's vector at layer $l$ to the layer's mean residual norm (`alpha = 0.11` = uniform 11% push).
   - *Code-switching after token 48 (`fr_to_en: 0.2`, `de_to_en: 0.4`):* Decaying to `0.0` let attention revert to the prompt language mid-answer. **`--tail-scale 0.35`** maintains a gentle 35% steering floor after step 48.
   - Result: **LFS `0.891`** (`en: 1.000`, `de: 0.978`, `ko: 0.978`, `ar: 0.956`, `ru: 0.933`) and **`0.875` LSS** (`+0.388` over baseline).
6. **Why Steering v4 (`pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb`, `0.939` `k=10` / `0.929` `k=70`) Jumped `+0.064` LSS:**
   - **Soft prompt KV nudging (`--prompt-scale 0.30`):** Gently aligns earlier prompt key/value representations during prefill to stop token-0 source-script leaks (`ar_to_hi`, `ja_to_ar`).
   - **Adaptive `--loop-backoff`:** Tracks repeating tokens/words at decoding time and throttles steering down (`0.25x` on 2-repeat, `0.0x` on confirmed loop) to rescue `OR` (`0.880 → 0.952`) and `LQ` (`0.854 → 0.940`).
7. **Why Steering v5 (`..._pfs1.35_pg0.40_lb_al`, `0.961` `k=10` / `0.954` `k=70`) Reached Peak Llama Performance:**
   - **Prefill boost (`--prefill-scale 1.35`) + closed-loop projection gating (`--proj-gain 0.40`):** Gives a sharper step-0 push on the assistant boundary token while dynamically throttling or boosting decoding steps based on residual target-language alignment $z$.
   - **Decoding anti-loop guard (`--anti-loop`):** `AdjacentRepeatLogitsProcessor` prevents 2–10-token subword and 2–4-word loops before bad tokens enter the KV cache, lifting complete `k=70` across all 6,300 items from `0.929` → **`0.954` LSS** (Spanish `0.871 → 0.961`, French `0.930 → 0.974`, all 10 targets `≥ 0.925`).

---

## 5. Model 2 (`CohereLabs/tiny-aya-global`): Results & Analysis

### Summary Table (All 90 Pairs)
| Iteration | Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| **Prompting Baseline** *(disallowed)* | `run_baseline.py --instruction english` (`k=10`) | `0.928` | `0.999` | `0.995` | **`0.973`** |
| **Steering v1 (`k=10`)** | `pw_lnorm_a0.08_half_w48dt0.35` (`--layers half-last` = `18–35`) | `0.877` | `0.906` | `0.906` | `0.896` |
| **Steering v1 (Full `k=70`)** | `pw_lnorm_a0.08_half_w48dt0.35` across all 6,300 items (`3 × 30`-pair split) | `0.905` | `0.911` | `0.910` | `0.909` |
| **Steering v2 (`k=10`)** | `pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb` (`--layers 18-32 --prompt-scale 0.20 --loop-backoff`) | `0.913` | `0.968` | `0.966` | `0.949` |
| **Steering v2 (Full `k=70`)** | `pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb` across all 6,300 items (`3 × 30`-pair split) | **`0.935`** | `0.972` | `0.972` | `0.959` |
| **Steering v3 (`k=10`)** | `pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.3_pg0.40_lb_al` (`+ --prefill-scale 1.3 --proj-gain 0.40 --anti-loop`) | `0.931` | **`0.991`** | **`0.991`** | `0.970` |
| **Steering v3 (Full `k=70`, Best)** | `pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.3_pg0.40_lb_al` across all 6,300 items (`3 × 30`-pair split) | **`0.945`** | `0.985` | `0.987` | **`0.972`** |

### Key Insights on `tiny-aya-global`
- **Architecture adjustment & cutoff (`18–32`):** `tiny-aya-global` has **36 layers** (`half-last` steers 18 layers `18–35` vs. Llama's 10 layers `16–25`). In v1 sweeps, `alpha = 0.11` (`0.680` LFS) and `0.15` (`0.360` LFS) over-steered into loops (`"У Симп Тим..."`), whereas `alpha = 0.08` hit `0.896` `k=10` / `0.909` `k=70`. Stopping before final logit layers (`--layers 18-32`) + `--prompt-scale 0.20 --loop-backoff` (v2) jumped `k=70` from `0.909 → 0.959 LSS`.
- **v3 (`--prefill-scale 1.3 --proj-gain 0.40 --anti-loop`) beats prompting `LFS`:** Adding closed-loop projection gating (`--proj-gain 0.40`), `--prefill-scale 1.3`, and `AdjacentRepeatLogitsProcessor` (`--anti-loop`) raised complete `k=70` performance across all 6,300 items to **`0.972` LSS** (`0.945` LFS, `0.985` OR, `0.987` LQ) — beating even the disallowed English prompting oracle on overall `LFS` (`0.945` vs `0.928`), with all 10 target languages `≥ 0.948` LSS.

---

## 6. Result Files & Track 1 Summary
- All organized Track 1 score tables are saved under `results/t1/`:
  - [Llama-3.1 Baseline](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/01_baseline_prompting_english_k10.md) · [Steering v1](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/02_steering_v1_ovr_norm_a2_l16-31_k10_lfs.md) · [Steering v2](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/03_steering_v2_pw_raw_a0.18_l16-25_w48d_k10_lfs.md) · [Steering v3 (`k=10` Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/04_steering_v3_pw_lnorm_a0.11_l16-25_w48dt0.35_k10_judged.md) · [Steering v3 (`k=70` Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/05_steering_v3_pw_lnorm_a0.11_l16-25_w48dt0.35_k70_complete_judged.md) · [Steering v4 (`k=10`, `0.939`)](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/06_steering_v4_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k10_judged.md) · [Steering v4 (Full `k=70`, `0.929`)](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/07_steering_v4_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb_k70_complete_judged.md) · [Steering v5 (`k=10`, `0.961`)](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/08_steering_v5_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_pfs1.35_pg0.40_lb_al_k10_judged.md) · [Steering v5 (Full `k=70`, Best `0.954`)](file:///D:/clas/CLaS-SemEval-2027/results/t1/Llama-3.1-8B-Instruct/09_steering_v5_pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_pfs1.35_pg0.40_lb_al_k70_complete_judged.md)
  - [tiny-aya-global Baseline](file:///D:/clas/CLaS-SemEval-2027/results/t1/tiny-aya-global/01_baseline_prompting_english_k10.md) · [Steering v1 (`k=10` Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t1/tiny-aya-global/02_steering_v1_pw_lnorm_a0.08_half_w48dt0.35_k10_judged.md) · [Steering v1 (`k=70` Judged)](file:///D:/clas/CLaS-SemEval-2027/results/t1/tiny-aya-global/03_steering_v1_pw_lnorm_a0.08_half_w48dt0.35_k70_complete_judged.md) · [Steering v2 (`k=10`, `0.949`)](file:///D:/clas/CLaS-SemEval-2027/results/t1/tiny-aya-global/04_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k10_judged.md) · [Steering v2 (Full `k=70`, `0.959`)](file:///D:/clas/CLaS-SemEval-2027/results/t1/tiny-aya-global/05_steering_v2_pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb_k70_complete_judged.md) · [Steering v3 (`k=10`, `0.970`)](file:///D:/clas/CLaS-SemEval-2027/results/t1/tiny-aya-global/06_steering_v3_pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.3_pg0.40_lb_al_k10_judged.md) · [Steering v3 (Full `k=70`, Best `0.972`)](file:///D:/clas/CLaS-SemEval-2027/results/t1/tiny-aya-global/07_steering_v3_pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.3_pg0.40_lb_al_k70_complete_judged.md)
- **Complete Track 1 status:**
  1. *(Done)* Both models verified across all 6,300 `k=70` items: **`Llama v5 = 0.954 LSS`** (`0.961` at `k=10`) and **`tiny-aya v3 = 0.972 LSS`** (`0.945` LFS, beating the prompting baseline's `0.928` LFS!).
