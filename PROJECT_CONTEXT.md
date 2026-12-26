# CLaS SemEval 2027 — Project Context & Architecture

> **Last Updated:** 2026-12-20  
> **Repository:** `d:\CODE FODH\NLP CLAS TASK\clas-semeval` (branch: `main`, clean working tree)

---

## 1. Project Objective & Rules
- **Shared Task:** CLaS SemEval 2027 (Cross-Lingual Alignment and Steering).
- **Goal:** Control the output language of pretrained multilingual LLMs at inference time using **internal interventions** (activation steering), without prompt-based language instructions (e.g. `"Answer in Hindi"` is **disallowed** for official submissions).
- **Official Models:**
  1. `meta-llama/Llama-3.1-8B-Instruct` (32 decoder layers, `hidden_size = 4096`)
  2. `CohereLabs/tiny-aya-global` (36 decoder layers, `hidden_size = 2048`)
- **Evaluation Metric (`LSS`):** Harmonic mean of three `[0, 1]` scores (`evaluate.py`):
  - **LFS (Language Forcing Success):** Fraction of outputs whose `facebook/fasttext-language-identification` prediction (with `min_confidence = 0.9` and CJK script fallback) matches the target language.
  - **OR (Output Relevance):** `Qwen/Qwen3-8B` LLM-as-a-judge score in `{0, 1, 2}` normalized to `[0, 1]`.
  - **LQ (Language Quality):** `Qwen/Qwen3-8B` LLM-as-a-judge score in `{0, 1, 2}` normalized to `[0, 1]`.

---

## 2. Repository Structure & Core Scripts
- `clas/languages.py`: Language registry (23 languages with ISO 639-1, FLORES-200 codes, Joshi resource class), `HIGH` (10), `LOW` (10), `T3_TARGETS` (`ja`, `de`, `ru`), and `pairs(track)`.
- `clas/hf_utils.py`: `load_model_and_tokenizer`, `get_decoder_layers` (`model.layers`), `format_chat_prompts`, and deterministic `generate_batched` (`do_sample=False`).
- `clas/io_utils.py`: File I/O, `load_questions`, `resolve_vllm_dtype` (`float16` on pre-Ampere like T4, `bfloat16` on A100/H100), `resolve_backend` (`vllm` vs `transformers`).
- `download_data.py`: Downloads FLORES-200 `dev+devtest` (2,009 parallel sentences/lang) to `data/train/` and CLaS-Bench (70 parallel questions/lang) to `data/validation/`.
- `extract_vectors.py`: Runs forward passes over `data/train/` and pools **last-token** hidden states on CPU in `float64` to compute per-language means $\mu_{\text{lang}}^{(l)}$ and one-vs-rest vectors (`diffmean_ovr`), saved to `vectors/<model>_<track>_diffmean.pt`.
- `run_steering.py`: Registers PyTorch forward hooks on selected decoder layers during `model.generate()`. Supports:
  - `--mode pairwise` (`means[tgt] - means[src]`) or `ovr`
  - `--match-layer-norm` (scales vector per layer to mean residual norm so `--alpha` is a fraction of residual norm)
  - `--steer-window N --decay --tail-scale T` (linearly decays steering over first `N` generated tokens down to floor `T`)
  - `--prompt-scale` (optional scaling of non-final prompt tokens on prefill; default steers only last prompt token)
  - `--loop-backoff` (cuts steering to `0.25x` on token repeat and `0.0x` on confirmed loops)
  - `-k` / `--num-questions` (limits questions per language; `None` = all 70)
- `run_baseline.py`: Prompting baseline (reference only, disallowed for official submission).
- `evaluate.py`: Computes `LFS`, `OR`, `LQ`, and `LSS` (`--skip-judge` for fast `LFS`-only sanity checks).
- `evaluate_refusal.py`: Bonus track refusal evaluation.
- `TRACK1.md`, `TRACK2.md`, `TRACK3.md`, `EXPERIMENTS.md`, `GLOSSARY.md`: Detailed experiment logs and reports.

---

## 3. Current Progress & Results

### Track 1 (High-Resource → High-Resource, 90 pairs)
- **Llama-3.1-8B-Instruct:**
  - Prompting baseline (`k=10`): `0.487` LSS (`LFS=0.244`, `OR=0.995`, `LQ=0.935`)
  - Steering v3 (`pw_lnorm_a0.11_l16-25_w48dt0.35`): `0.875` LSS (`k=10`), **`0.885` LSS** (`k=70` full 6,300 items; `LFS=0.915`, `OR=0.879`, `LQ=0.862`) — *this is the ~88% result*.
  - Steering v4 (`pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb`, `k=10`): **`0.939` LSS**
- **tiny-aya-global:**
  - Prompting baseline (`k=10`): `0.973` LSS
  - Steering v1 (`pw_lnorm_a0.08_half_w48dt0.35`): `0.896` LSS (`k=10`), **`0.909` LSS** (`k=70` full 6,300 items)
  - Steering v2 (`pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb`, `k=10`): **`0.949` LSS**

### Track 2 (High-Resource → Low-Resource, 100 pairs) — **Current Focus**
- **tiny-aya-global (`notebooks/t2_tiny_aya_global.ipynb`, `k=10` = 1,000 items):**
  - Prompting baseline (`english`): **`0.978` LSS** (`LFS=0.953`, `OR=0.995`, `LQ=0.988`)
  - Steering v1 (`pw_lnorm_a0.08_half_w48dt0.22`): **`0.899` LSS** (`LFS=0.885`, `OR=0.914`, `LQ=0.897`)
  - Vectors: `vectors/tiny-aya-global_all_diffmean.pt` (all 23 languages, `extract_vectors.py --track all --batch-size 16`).
- **Llama-3.1-8B-Instruct (`notebooks/t2_llama3_1_8b.ipynb`, `k=10`):**
  - Prompting baseline (`english`): `0.702` LSS (`LFS=0.492`)
  - Steering v1 (`pw_lnorm_a0.10_l16-25_w48dt0.22`): **`0.761` LSS** (`LFS=0.729`, `OR=0.835`, `LQ=0.729`)

### Track 3 (All 20 → `ja`/`de`/`ru`)
- Baseline and Steering v1 (`k=10`) judged results exist in `results/t3/`.

---

## 4. Expanding T2 `tiny-aya-global` from `k=10` to Full `k=70`
- **Total items:** 100 pairs × 70 questions = **7,000 items** (vs. 1,000 at `k=10`).
- **Required changes in `notebooks/t2_tiny_aya_global.ipynb`:**
  1. In **Cell 3** (`run_steering.py`) and **Cell 1** (`run_baseline.py`, if re-running baseline): remove `-k 10` and change `--out generations_k10` to `--out generations` (or omit `--out`, which defaults to `generations`).
  2. In **Cell 3** & **Cell 4**: update `--gen-dir` from `generations_k10/...` to `generations/...`.
  3. **Runtime consideration:** On Kaggle `T4 x2`, 7,000 generations + `Qwen3-8B` judging may exceed single-session time limits; consider splitting pairs if needed (as done in Track 1's 3×30-pair split) or using `--overwrite` carefully.
