# CLaS-SemEval-2027 Glossary — Key Terms & Concepts

Plain-language reference for all task terms, metrics, interpretability concepts, steering flags, and repository files used in this project.

---

## 1. Shared Task & Tracks
- **CLaS (Cross-Lingual Alignment and Steering):** SemEval-2027 shared task focused on controlling an LLM's output language via **inference-time internal interventions** rather than prompt instructions.
- **Track 1 (`t1` — High-Resource Steering):** Steer inputs from 10 high-resource languages (`ar, de, en, es, fr, ja, zh, ru, hi, ko`) into the other 9 (`90` cross-lingual pairs).
- **Track 2 (`t2` — Low-Resource Steering):** Steer inputs from the 10 Track 1 languages into 10 low-resource target languages (`cs, el, fa, vi, uk, mt, no, sw, th, tr` — `100` pairs).
- **Track 3 (`t3` — Full Multi-Language Steering):** Steer inputs from all 20 languages (19 sources) into one selected target language (`ja`, `de`, or `ru` — `19` pairs per target).
- **Bonus Track (`bonus` — Multilingual Refusal):** Steer inputs from the 10 Track 1 languages (including same-language pairs — `100` pairs) to refuse answering in the target language.

---

## 2. Datasets & Models
- **FLORES-200 (`data/train/`):** 2,009 **parallel** sentences per language (`dev + devtest`) where line $i$ has the exact same meaning across all 23 languages. Used offline by [extract_vectors.py](extract_vectors.py) to isolate language directions.
- **CLaS-Bench (`data/validation/`):** 70 parallel open-ended questions per language used to validate steering performance. (Official test evaluation uses 100 unseen questions per language.)
- **Required Target Models:**
  - `meta-llama/Llama-3.1-8B-Instruct` (32 layers, `hidden_size=4096`)
  - `CohereLabs/tiny-aya-global` (36 layers, `hidden_size=2048`)
- **Evaluation Models:**
  - `facebook/fasttext-language-identification`: Fast language-ID classifier used for `LFS`.
  - `Qwen/Qwen3-8B`: Open LLM judge used for `OR` and `LQ` in [evaluate.py](evaluate.py) (and `RR` in [evaluate_refusal.py](evaluate_refusal.py)).

---

## 3. Evaluation Metrics ([evaluate.py](evaluate.py))
- **LFS (Language Forcing Success, `0–1`):** Fraction of outputs detected in the requested target language by fastText LID (with a CJK script check and `0.9` confidence threshold).
- **OR (Output Relevance, `0–1`):** LLM-judge score (`0`, `1`, or `2`, normalized to `[0, 1]`) measuring whether the response coherently addresses the input question regardless of language.
- **LQ (Language Quality, `0–1`):** LLM-judge score (`0`, `1`, or `2`, normalized to `[0, 1]`) measuring grammar, spelling, word choice, and natural fluency.
- **LSS (Language Steering Score, `0–1`):** Primary ranking metric—the **harmonic mean** of `LFS`, `OR`, and `LQ`. Because it is a harmonic mean, if *any* single metric drops near `0` (e.g., wrong language or fluent gibberish), `LSS` collapses toward `0`.
- **RR / RSS (Bonus Track, [evaluate_refusal.py](evaluate_refusal.py)):** Refusal Rating (`0` = no refusal, `1` = generic refusal, `2` = specific refusal) and Refusal Steering Score (harmonic mean of `LFS` and `RR`).
- **`--skip-judge`:** Fast evaluation mode that runs only fastText `LFS` without loading `Qwen/Qwen3-8B`.

---

## 4. Interpretability & Steering Concepts
- **Prompting Baseline vs. Internal Intervention:**
  - *Prompting* adds text like `"Respond in Hindi."` to the prompt ([run_baseline.py](run_baseline.py)). This is **disallowed** as an official submission and serves only as a reference benchmark.
  - *Internal Intervention* feeds **only the raw question** and modifies hidden activations inside the model during inference ([run_steering.py](run_steering.py)).
- **Residual Stream (Hidden States):** The internal vector (e.g. `4096` numbers in Llama-3.1, `2048` in `tiny-aya-global`) passed from layer to layer inside the transformer.
- **Transformer Layers (`--layers`):**
  - *Early layers* read and encode the question's meaning.
  - *Middle-late layers* (e.g. `16-25` in Llama-3.1, `half-last` in `tiny-aya-global`) strongly encode output language.
  - *Final layers* convert hidden states into next-token vocabulary probabilities; leaving the very last layers unsteered often prevents repetition loops.
- **PyTorch Forward Hook:** A small callback attached to decoder layers during `model.generate()` that adds our steering vector to layer outputs without changing model weights.
- **Prefill vs. Decoding Steps:**
  - *Prefill (`step = 0`):* Processing the input prompt in one pass. Our hook steers **only the last prompt token** (the assistant start token) so the user question isn't distorted.
  - *Decoding (`step >= 1`):* Generating one new token at a time using the **KV cache**.
- **DiffMean (Difference-in-Means):** Computing the average activation $\mu_{\text{lang}}^{(l)}$ per language from FLORES-200 and subtracting language means to isolate a pure language direction:
  - **`ovr` (One-vs-Rest):** $\mu_{\text{target}}^{(l)} - \text{mean}_{s \neq \text{target}}(\mu_s^{(l)})$.
  - **`pairwise`:** $\mu_{\text{target}}^{(l)} - \mu_{\text{source}}^{(l)}$ — actively subtracts the prompt's source language while adding the target language.
- **`--alpha` (Steering Strength):** Multiplier controlling how strongly the steering vector is added (`hidden + alpha * vec`).
- **`--normalize` vs. `--match-layer-norm`:**
  - `--normalize` forces every layer's vector to unit length (`1.0`), ignoring how residual stream norms grow across layers.
  - `--match-layer-norm` scales each `(src, tgt)` vector at layer $l$ to match the average residual-stream norm at layer $l$, making `--alpha` a consistent fraction of the residual norm across both layers and language pairs.
- **Token Decay (`--steer-window`, `--decay`, `--tail-scale`):**
  - Instead of applying `100%` steering on every token up to `max_tokens=1024`, `--steer-window N --decay` fades strength linearly over the first `N` tokens down to `--tail-scale` (e.g. `0.35`).
  - Prevents **over-steering / repetition collapse** (`"ज ज ज..."`, `"Los Los..."`) while the non-zero `--tail-scale` prevents **code-switching** (drifting back to the source language mid-answer).
- **`--prompt-scale` & `--prefill-scale`:** Softly nudge earlier prompt key/value tokens during prefill (`--prompt-scale`, e.g. `0.25–0.35`) to stop token-0 source-script leaks, and scale the final assistant-boundary prefill push (`--prefill-scale`, e.g. `1.30–1.35`) so decoding begins strongly in the target language.
- **Closed-Loop Projection Gating (`--proj-gain`):** Dynamically adjusts steering strength at each step using residual alignment toward `(u_tgt - u_src)`, boosting weak steps and throttling already-aligned steps to avoid over-steering.
- **Adaptive `--loop-backoff` & `--anti-loop` (`AdjacentRepeatLogitsProcessor`):** `--loop-backoff` throttles steering (`0.25x` → `0.0x`) if consecutive repeating tokens/words appear; `--anti-loop` masks logits that would form 2–10-token subword loops or 2–4-word loops before they enter the KV cache.
- **Bonus Track Refusal Flags (`bonus` branch):** `--mode prompt|instruct|assistant` (harmful vs. harmless prompts or balanced refuse vs. comply templates), `--lang-debias-dir` (10-language chat-boundary SVD subspace orthogonalization), `--orthogonalize-all` / `--orthogonalize` (projecting refusal orthogonal to language directions), and `--same-lang-mode ovr` (preventing English-derived refusal vectors from flipping non-English self-pairs into English).

---

## 5. Practical Workflow & Hardware Flags
- **`-k` (`--num-questions`):** Limits evaluation/generation to the first $k$ questions per pair (e.g. `-k 10` for fast Kaggle screening vs. all `70` validation questions).
- **`--dtype auto`:** Uses `float16` on pre-Ampere GPUs (Kaggle `T4` / `P100`) and `bfloat16` on Ampere+ GPUs (`A100` / `H100`).
- **`--backend auto`:** Uses `vllm` when installed (A100/H100) and automatically falls back to `transformers` when `vllm` is unavailable (e.g. Kaggle Python 3.13).
- **Project Documentation & Outputs:**
  - [EXPERIMENTS.md](EXPERIMENTS.md): Master log of all runs, sweeps, and scores.
  - [TRACK1.md](TRACK1.md): Full Track 1 narrative, diagnostics, and gains.
  - `results/`: Organized markdown score tables per track and model.
  - `notebooks/`: Reproducible Kaggle notebooks per model/track.
