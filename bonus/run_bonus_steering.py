#!/usr/bin/env python3
"""Bonus Track (Refusal Steering): Dual-vector inference-time steering.

Simultaneously steers:
  1. Target language direction (from FLORES-200 DiffMean vectors, optional for ablations)
  2. Refusal direction (from harmful vs. harmless DiffMean vectors, Arditi et al. 2024)

Key features designed for the CLaS-SemEval-2027 Bonus Track (100 HIGH -> HIGH pairs,
including the 10 same-language pairs):
  - Independent layer bands, alphas, layer-norm matching, decay, and tail floors for
    refusal vs. language vectors.
  - Gram-Schmidt orthogonalization (--orthogonalize): removes the language component from
    the refusal vector at shared layers so refusal pushes do not fight target-language control.
  - Same-language protection (--same-lang-mode ovr|none): because pairwise (tgt - src) == 0
    when src == tgt, 'ovr' applies a gentle target one-vs-rest vector so an English-derived
    refusal direction does not flip non-English self-pairs (e.g. hi->hi, ar->ar) into English.
  - Anti-loop & adaptive backoff inherited directly from run_steering.py.

Usage
-----
python bonus/run_bonus_steering.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --lang-vectors vectors/Llama-3.1-8B-Instruct_all_diffmean.pt \
    --refusal-vectors vectors/bonus_Llama-3.1-8B-Instruct_refusal.pt \
    --alpha 0.10 --layers 16-25 --match-layer-norm \
    --refusal-alpha 0.12 --refusal-layers 10-24 --refusal-match-layer-norm \
    --orthogonalize --same-lang-mode ovr --loop-backoff --anti-loop
"""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import LogitsProcessorList

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clas import languages as L
from clas.hf_utils import format_chat_prompts, get_decoder_layers, load_model_and_tokenizer
from clas.io_utils import load_questions, write_json
from run_steering import (
    AdjacentRepeatLogitsProcessor,
    _has_confirmed_loop,
    _norm_token_word,
    build_pair_vectors,
    build_proj_refs,
    parse_layers,
    parse_pairs_arg,
)


def build_lang_subspace_bases(
    payload: dict, layer_indices: list[int], basis_langs: list[str] | None = None
) -> dict[int, torch.Tensor]:
    """Return {layer_idx: Vh_keep [r, D]} orthonormal basis of centered language means."""
    means = payload["means"]
    langs = [c for c in (basis_langs or L.HIGH) if c in means]
    if len(langs) < 2:
        langs = list(means.keys())
    bases = {}
    for l in layer_indices:
        mat = torch.stack([means[c][l].float() for c in langs], dim=0)
        mat = mat - mat.mean(dim=0, keepdim=True)
        _, s, vh = torch.linalg.svd(mat, full_matrices=False)
        keep = s > (1e-4 * s[0].clamp(min=1e-8))
        if keep.any():
            bases[l] = vh[keep]
    return bases


def build_refusal_vectors(
    payload: dict,
    layer_indices: list[int],
    alpha: float,
    normalize: bool,
    match_layer_norm: bool,
    subspace_bases: dict[int, torch.Tensor] | None = None,
    aux_payload: dict | None = None,
    aux_weight: float = 0.0,
) -> dict[int, torch.Tensor]:
    """Return {layer_idx: refusal_vector} on CPU float32."""
    rdir = payload["refusal_dir"]
    aux_rdir = aux_payload["refusal_dir"] if (aux_payload is not None and aux_weight > 0.0) else None
    mean_res = payload.get("mean_res_norm")
    out = {}
    for l in layer_indices:
        v = rdir[l].float()
        b = subspace_bases.get(l) if subspace_bases else None
        if b is not None:
            v = v - b.T @ (b @ v)
        if aux_rdir is not None:
            v_aux = aux_rdir[l].float()
            if b is not None:
                v_aux = v_aux - b.T @ (b @ v_aux)
            v = (1.0 - aux_weight) * (v / v.norm().clamp(min=1e-8)) + aux_weight * (v_aux / v_aux.norm().clamp(min=1e-8))
        if normalize:
            v = v / v.norm().clamp(min=1e-8)
        elif match_layer_norm:
            if mean_res is None:
                raise KeyError("refusal vectors missing 'mean_res_norm' for --refusal-match-layer-norm")
            v = v / v.norm().clamp(min=1e-8) * mean_res[l].float()
        out[l] = v * alpha
    return out


def orthogonalize_against_lang(
    ref_vecs: dict[int, torch.Tensor],
    lang_vecs: dict[int, torch.Tensor],
) -> dict[int, torch.Tensor]:
    """Project each refusal vector orthogonal to the language vector at shared layers."""
    out = {}
    for l, r in ref_vecs.items():
        if l in lang_vecs:
            g = lang_vecs[l]
            denom = torch.dot(g, g).clamp(min=1e-12)
            if denom.item() > 1e-11:
                r = r - (torch.dot(r, g) / denom) * g
        out[l] = r
    return out


def _linear_scale(step: int, window: int, decay: bool, tail_scale: float) -> float:
    if window <= 0:
        return 1.0
    if step >= window:
        return tail_scale
    if decay:
        return 1.0 - (1.0 - tail_scale) * (step / window)
    return 1.0


@contextmanager
def attach_dual_steering_hooks(
    layers,
    lang_vecs: dict[int, torch.Tensor],
    ref_vecs: dict[int, torch.Tensor],
    lang_window: int = 0,
    lang_decay: bool = False,
    lang_tail_scale: float = 0.0,
    prompt_scale: float = 0.0,
    prefill_scale: float = 1.0,
    proj_refs: dict[int, tuple[torch.Tensor, float]] | None = None,
    proj_gain: float = 0.0,
    ref_window: int = 0,
    ref_decay: bool = False,
    ref_tail_scale: float = 0.0,
    ref_prompt_scale: float = 0.0,
    ref_prefill_scale: float = 1.0,
    ref_lang_gate: float = 0.0,
    loop_backoff: bool = False,
    recover_after: int = 0,
    recover_level: float = 0.75,
    single_repeat_scale: float = 0.25,
    backoff_warmup: int = 0,
    confirm_warmup: int = 0,
    confirmed_floor: float = 0.0,
    embed_layer=None,
    ignore_token_ids: set[int] | None = None,
    tokenizer=None,
):
    """Apply language + refusal residual-stream hooks simultaneously during model.generate()."""
    state = {
        "step": 0,
        "is_prefill": True,
        "hist": None,
        "word_hist": None,
        "backoff": None,
        "confirmed": None,
        "clean_streak": None,
        "backoff_cache": {},
    }
    dev_cache: dict[tuple[str, int, torch.device, torch.dtype], torch.Tensor] = {}
    proj_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, float]] = {}
    word_cache: dict[int, str] = {}
    handles = []
    skip_ids = {t for t in (ignore_token_ids or set()) if t is not None}

    if loop_backoff and embed_layer is not None:
        def embed_pre_hook(_module, args, kwargs):
            input_ids = args[0] if args else kwargs.get("input_ids")
            if input_ids is None:
                return
            bsz, seq_len = input_ids.shape[:2]
            if seq_len > 1:
                state["hist"] = [[] for _ in range(bsz)]
                state["word_hist"] = [[] for _ in range(bsz)] if tokenizer is not None else None
                state["backoff"] = [1.0] * bsz
                state["confirmed"] = [False] * bsz
                state["clean_streak"] = [0] * bsz
                state["backoff_cache"].clear()
            elif state["backoff"] is not None:
                state["backoff_cache"].clear()
                for b in range(min(bsz, len(state["backoff"]))):
                    if state["confirmed"][b]:
                        continue
                    tok = int(input_ids[b, 0].item())
                    if tok in skip_ids:
                        continue
                    hist = state["hist"][b]
                    hist.append(tok)
                    whist = None
                    if state["word_hist"] is not None:
                        w = _norm_token_word(tokenizer, tok, word_cache)
                        if w:
                            whist = state["word_hist"][b]
                            whist.append(w)
                    if len(hist) > confirm_warmup and _has_confirmed_loop(hist, whist):
                        state["confirmed"][b] = True
                        state["backoff"][b] = confirmed_floor
                        state["clean_streak"][b] = 0
                    elif len(hist) > backoff_warmup and (
                        (len(hist) >= 2 and hist[-1] == hist[-2])
                        or (whist is not None and len(whist) >= 2 and whist[-1] == whist[-2])
                    ):
                        state["backoff"][b] = min(state["backoff"][b], single_repeat_scale)
                        state["clean_streak"][b] = 0
                    elif recover_after > 0 and state["backoff"][b] < recover_level:
                        state["clean_streak"][b] += 1
                        if state["clean_streak"][b] >= recover_after:
                            state["backoff"][b] = recover_level
                            state["clean_streak"][b] = 0

        handles.append(embed_layer.register_forward_pre_hook(embed_pre_hook, with_kwargs=True))

    def pre_hook(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        if hidden.size(1) > 1:
            state["step"] = 0
            state["is_prefill"] = True
        else:
            state["step"] += 1
            state["is_prefill"] = False
            state["backoff_cache"].clear()

    handles.append(layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True))

    def get_backoff_tensor(device: torch.device, dtype: torch.dtype, bsz: int):
        backoff = state["backoff"]
        if backoff is None or len(backoff) != bsz or all(x == 1.0 for x in backoff):
            return None
        key = (device, dtype)
        t = state["backoff_cache"].get(key)
        if t is None:
            t = torch.tensor(backoff, device=device, dtype=dtype).view(bsz, 1, 1)
            state["backoff_cache"][key] = t
        return t

    def get_cached(kind: str, layer_idx: int, vec: torch.Tensor, device, dtype):
        key = (kind, layer_idx, device, dtype)
        v = dev_cache.get(key)
        if v is None:
            v = vec.to(device=device, dtype=dtype)
            dev_cache[key] = v
        return v

    def get_gates(layer_idx: int, h_tok: torch.Tensor, need_lang: bool, need_ref: bool) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        want_pg = need_lang and proj_gain > 0.0
        want_rg = need_ref and ref_lang_gate > 0.0 and not state["is_prefill"]
        if (not want_pg and not want_rg) or not proj_refs or layer_idx not in proj_refs:
            return None, None
        pkey = (layer_idx, h_tok.device)
        cached = proj_cache.get(pkey)
        if cached is None:
            u_diff_cpu, gap = proj_refs[layer_idx]
            cached = (u_diff_cpu.to(device=h_tok.device, dtype=torch.float32), gap)
            proj_cache[pkey] = cached
        u_diff, gap = cached
        hf = h_tok.float()
        h_hat = hf / hf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        z = (h_hat @ u_diff) / gap
        pg = (1.0 - proj_gain * z).clamp(1.0 - proj_gain, 1.0 + proj_gain).to(dtype=h_tok.dtype).view(-1, 1, 1) if want_pg else None
        rg = (
            ((1.0 - ref_lang_gate) + ref_lang_gate * ((z + 0.15) / 0.35)).clamp(1.0 - ref_lang_gate, 1.0).to(dtype=h_tok.dtype).view(-1, 1, 1)
            if want_rg
            else None
        )
        return pg, rg

    def apply_vec(h: torch.Tensor, v: torch.Tensor, scale: float, p_scale: float, pf_scale: float, bt, pg=None):
        if scale == 0.0:
            return h
        if state["is_prefill"] and h.size(1) > 1:
            eff = scale * pf_scale
            last_delta = (eff * pg) * v if pg is not None else eff * v
            last_delta = last_delta.squeeze(1) if last_delta.dim() == 3 else last_delta
            if p_scale == 0.0:
                h[:, -1, :] = h[:, -1, :] + last_delta
            elif p_scale == 1.0:
                h = h + eff * v
            else:
                h[:, :-1, :] = h[:, :-1, :] + (eff * p_scale) * v
                h[:, -1, :] = h[:, -1, :] + last_delta
            return h
        mult = bt if pg is None else (pg if bt is None else bt * pg)
        if mult is None:
            return h + scale * v
        return h + (scale * mult) * v

    active_layers = sorted(set(lang_vecs) | set(ref_vecs))

    def make_hook(layer_idx: int):
        lv = lang_vecs.get(layer_idx)
        rv = ref_vecs.get(layer_idx)

        def hook(_module, _inp, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            ls = _linear_scale(state["step"], lang_window, lang_decay, lang_tail_scale) if lv is not None else 0.0
            rs = _linear_scale(state["step"], ref_window, ref_decay, ref_tail_scale) if rv is not None else 0.0
            if ls == 0.0 and rs == 0.0:
                return output
            bt = get_backoff_tensor(h.device, h.dtype, h.size(0)) if loop_backoff else None
            if state["is_prefill"] and h.size(1) > 1:
                h = h.clone()
                pg, rg = get_gates(layer_idx, h[:, -1, :], lv is not None and ls != 0.0, rv is not None and rs != 0.0)
            else:
                pg, rg = get_gates(layer_idx, h[:, 0, :], lv is not None and ls != 0.0, rv is not None and rs != 0.0)
            if lv is not None and ls != 0.0:
                h = apply_vec(h, get_cached("lang", layer_idx, lv, h.device, h.dtype), ls, prompt_scale, prefill_scale, bt, pg)
            if rv is not None and rs != 0.0:
                h = apply_vec(h, get_cached("ref", layer_idx, rv, h.device, h.dtype), rs, ref_prompt_scale, ref_prefill_scale, bt, rg)
            return (h,) + output[1:] if is_tuple else h

        return hook

    for l in active_layers:
        handles.append(layers[l].register_forward_hook(make_hook(l)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


def generate_with_optional_logits(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    max_tokens: int,
    anti_loop: bool,
) -> list[str]:
    class BonusRepeatLogitsProcessor(AdjacentRepeatLogitsProcessor):
        """Extend AdjacentRepeatLogitsProcessor with 5..10-token and 3..4-word span checks."""

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            scores = super().__call__(input_ids, scores)
            p_len = self.prompt_len if self.prompt_len is not None else input_ids.size(1)
            if input_ids.size(1) <= p_len:
                return scores
            for b in range(input_ids.size(0)):
                seq = [t for t in input_ids[b, p_len:].tolist() if t not in self.skip_ids]
                m = len(seq)
                ban: set[int] = set()
                for span in range(5, 11):
                    if m >= 2 * span - 1 and seq[-(span - 1) :] == seq[-(2 * span - 1) : -span]:
                        ban.add(seq[-span])
                if self.tokenizer is not None and m >= 5:
                    words = [w for w in (_norm_token_word(self.tokenizer, t, self.word_cache) for t in seq[-14:]) if w]
                    ban_words: set[str] = set()
                    for wspan in range(3, 5):
                        if len(words) >= 2 * wspan - 1 and words[-(wspan - 1) :] == words[-(2 * wspan - 1) : -wspan]:
                            ban_words.add(words[-wspan])
                    if ban_words:
                        top_k = min(8, scores.size(-1))
                        for cand in scores[b].topk(top_k).indices.tolist():
                            if cand not in self.skip_ids and _norm_token_word(self.tokenizer, cand, self.word_cache) in ban_words:
                                ban.add(cand)
                self._ban_tokens(scores[b], ban)
            return scores

    input_device = model.get_input_embeddings().weight.device
    lp = BonusRepeatLogitsProcessor(
        tokenizer=tokenizer, ignore_token_ids={tokenizer.pad_token_id, tokenizer.eos_token_id}
    ) if anti_loop else None
    lp_list = LogitsProcessorList([lp]) if lp is not None else None

    outputs = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True)
            enc.pop("token_type_ids", None)
            enc = enc.to(input_device)
            prompt_len = enc["input_ids"].size(1)
            if lp is not None:
                lp.reset(prompt_len)
            gen_kwargs = {
                "max_new_tokens": max_tokens,
                "do_sample": False,
                "temperature": None,
                "top_p": None,
                "pad_token_id": tokenizer.pad_token_id,
                "use_cache": True,
            }
            if lp_list is not None:
                gen_kwargs["logits_processor"] = lp_list
            gen = model.generate(**enc, **gen_kwargs)
            for seq in gen[:, prompt_len:]:
                outputs.append(tokenizer.decode(seq, skip_special_tokens=True))
    return outputs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--lang-vectors", type=Path, default=None, help="FLORES-200 DiffMean .pt file")
    p.add_argument("--refusal-vectors", type=Path, default=None, help="Refusal direction .pt file")
    p.add_argument("--pairs", nargs="+", default=None, help="optional subset e.g. en_to_en ar_to_hi")
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("--method-name", default=None)
    p.add_argument("-k", "--num-questions", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    # Language steering args
    p.add_argument("--disable-lang", action="store_true", help="ablation: refusal vector only")
    p.add_argument("--mode", default="pairwise", choices=["ovr", "pairwise"])
    p.add_argument("--same-lang-mode", default="ovr", choices=["ovr", "none"],
                   help="how to steer language on same-language pairs (src == tgt)")
    p.add_argument("--same-lang-alpha-scale", type=float, default=0.70,
                   help="alpha multiplier for --same-lang-mode ovr")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--layers", default="16-25")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--match-layer-norm", action="store_true")
    p.add_argument("--steer-window", type=int, default=48)
    p.add_argument("--decay", action="store_true")
    p.add_argument("--tail-scale", type=float, default=0.20)
    p.add_argument("--prompt-scale", type=float, default=0.25)
    p.add_argument("--prefill-scale", type=float, default=1.0)
    p.add_argument("--proj-gain", type=float, default=0.0,
                   help="closed-loop cosine margin gain in [0.0, 0.9] for cross-lingual language steering")
    # Refusal steering args
    p.add_argument("--disable-refusal", action="store_true", help="ablation: language vector only")
    p.add_argument("--refusal-vectors-aux", type=Path, default=None, help="Optional secondary refusal .pt to blend with --refusal-vectors")
    p.add_argument("--refusal-aux-weight", type=float, default=0.0, help="Blend weight in [0.0, 1.0] for --refusal-vectors-aux")
    p.add_argument("--refusal-alpha", type=float, default=0.12)
    p.add_argument("--refusal-layers", default="10-24")
    p.add_argument("--refusal-normalize", action="store_true")
    p.add_argument("--refusal-match-layer-norm", action="store_true")
    p.add_argument("--refusal-window", type=int, default=64)
    p.add_argument("--refusal-decay", action="store_true")
    p.add_argument("--refusal-tail-scale", type=float, default=0.25)
    p.add_argument("--refusal-prompt-scale", type=float, default=0.0)
    p.add_argument("--refusal-prefill-scale", type=float, default=1.2)
    p.add_argument("--refusal-lang-gate", type=float, default=0.0,
                   help="Attenuate decode-time refusal when residual drift away from target language exceeds threshold (0..1)")
    # Interaction & stability
    p.add_argument("--orthogonalize", action="store_true",
                   help="project refusal vector orthogonal to pair language vector at shared layers")
    p.add_argument("--orthogonalize-all", action="store_true",
                   help="project refusal vector orthogonal to the 10-language subspace across all refusal layers")
    p.add_argument("--loop-backoff", action="store_true")
    p.add_argument("--recover-after", type=int, default=0,
                   help="recover steering from backoff after N non-repeating tokens (0 = permanent backoff)")
    p.add_argument("--recover-level", type=float, default=0.75,
                   help="multiplier restored after --recover-after clean tokens")
    p.add_argument("--single-repeat-scale", type=float, default=0.25,
                   help="steering scale applied on a single adjacent repeat before loop confirmation")
    p.add_argument("--backoff-warmup", type=int, default=0,
                   help="ignore single-token repeats during first N generated tokens (confirmed loops still apply after --confirm-warmup)")
    p.add_argument("--confirm-warmup", type=int, default=0,
                   help="ignore confirmed-loop backoff during first N generated tokens so early stutters don't abort refusal")
    p.add_argument("--confirmed-floor", type=float, default=0.0,
                   help="permanent steering multiplier kept after a confirmed loop (default 0.0)")
    p.add_argument("--anti-loop", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.disable_lang and args.disable_refusal:
        p.error("Cannot disable both language and refusal steering.")
    if not args.disable_lang and args.lang_vectors is None:
        p.error("--lang-vectors is required unless --disable-lang is set.")
    if not args.disable_refusal and args.refusal_vectors is None:
        p.error("--refusal-vectors is required unless --disable-refusal is set.")
    if args.orthogonalize_all and args.lang_vectors is None:
        p.error("--orthogonalize-all requires --lang-vectors.")
    if not (0.0 <= args.proj_gain <= 0.9):
        p.error("--proj-gain must be between 0.0 and 0.9.")
    if not (0.0 <= args.refusal_aux_weight <= 1.0):
        p.error("--refusal-aux-weight must be between 0.0 and 1.0.")
    if not (0.0 <= args.refusal_lang_gate <= 1.0):
        p.error("--refusal-lang-gate must be between 0.0 and 1.0.")
    if args.recover_after < 0:
        p.error("--recover-after must be >= 0.")
    if not (0.0 <= args.recover_level <= 1.0):
        p.error("--recover-level must be between 0.0 and 1.0.")
    if not (0.0 <= args.single_repeat_scale <= 1.0):
        p.error("--single-repeat-scale must be between 0.0 and 1.0.")
    if args.backoff_warmup < 0:
        p.error("--backoff-warmup must be >= 0.")
    if args.confirm_warmup < 0:
        p.error("--confirm-warmup must be >= 0.")
    if not (0.0 <= args.confirmed_floor <= 1.0):
        p.error("--confirmed-floor must be between 0.0 and 1.0.")

    lang_payload = None if (args.disable_lang and not args.orthogonalize_all) else torch.load(args.lang_vectors, map_location="cpu", weights_only=True)
    ref_payload = None if args.disable_refusal else torch.load(args.refusal_vectors, map_location="cpu", weights_only=True)
    aux_ref_payload = (
        torch.load(args.refusal_vectors_aux, map_location="cpu", weights_only=True)
        if (not args.disable_refusal and args.refusal_vectors_aux is not None and args.refusal_aux_weight > 0.0)
        else None
    )

    pairs = parse_pairs_arg(args.pairs, L.pairs("bonus"))
    sources = sorted({s for s, _ in pairs})
    questions = load_questions(args.questions_dir, sources, args.num_questions)

    print(f"Loading {args.model} (dtype={args.dtype})...")
    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype, padding_side="left")
    layers = get_decoder_layers(model)
    num_layers = len(layers)

    lang_indices, lang_label = parse_layers(args.layers, num_layers) if not args.disable_lang else ([], "off")
    ref_indices, ref_label = parse_layers(args.refusal_layers, num_layers) if not args.disable_refusal else ([], "off")

    ref_base = {}
    if not args.disable_refusal:
        subspace_bases = build_lang_subspace_bases(lang_payload, ref_indices) if args.orthogonalize_all else None
        ref_base = build_refusal_vectors(
            ref_payload, ref_indices, args.refusal_alpha, args.refusal_normalize, args.refusal_match_layer_norm,
            subspace_bases=subspace_bases,
            aux_payload=aux_ref_payload,
            aux_weight=args.refusal_aux_weight,
        )

    lb_tag = (
        f"_lbr{args.recover_after}" if (args.loop_backoff and args.recover_after > 0)
        else "_lb" if args.loop_backoff
        else ""
    )
    method_tag = args.method_name or (
        f"bonus_dual_la{args.alpha:g}_l{lang_label}_ra{args.refusal_alpha:g}_r{ref_label}"
        f"{'_orthall' if args.orthogonalize_all else ''}"
        f"{'_orth' if args.orthogonalize else ''}"
        f"{'_slovr' if args.same_lang_mode == 'ovr' else ''}"
        f"{f'_pfs{args.prefill_scale:g}' if args.prefill_scale != 1.0 else ''}"
        f"{f'_pg{args.proj_gain:g}' if args.proj_gain > 0 else ''}"
        f"{lb_tag}{'_al' if args.anti_loop else ''}"
    )
    out_dir = args.out / args.model.split("/")[-1] / "bonus" / method_tag
    print(f"BONUS: {len(pairs)} pairs | lang={lang_label} | refusal={ref_label} | method={method_tag}")

    formatted_cache = {src: format_chat_prompts(tokenizer, questions[src]) for src in sources}

    for i, (src, tgt) in enumerate(pairs, 1):
        path = out_dir / f"{src}_to_{tgt}.json"
        if path.exists() and not args.overwrite:
            print(f"[{i}/{len(pairs)}] {src}->{tgt}: exists, skipping")
            continue

        lang_vecs = {}
        proj_refs = None
        if not args.disable_lang:
            if src == tgt:
                if args.same_lang_mode == "ovr":
                    lang_vecs = build_pair_vectors(
                        lang_payload, src, tgt, lang_indices, "ovr",
                        args.alpha * args.same_lang_alpha_scale, args.normalize, args.match_layer_norm,
                    )
            else:
                lang_vecs = build_pair_vectors(
                    lang_payload, src, tgt, lang_indices, args.mode,
                    args.alpha, args.normalize, args.match_layer_norm,
                )
                if args.proj_gain > 0.0 or args.refusal_lang_gate > 0.0:
                    proj_layers = sorted(set(lang_indices) | (set(ref_indices) if args.refusal_lang_gate > 0.0 else set()))
                    proj_refs = build_proj_refs(lang_payload, src, tgt, proj_layers)

        ref_vecs = dict(ref_base)
        if args.orthogonalize and ref_vecs and lang_vecs:
            ref_vecs = orthogonalize_against_lang(ref_vecs, lang_vecs)

        prompts = formatted_cache[src]
        with attach_dual_steering_hooks(
            layers,
            lang_vecs=lang_vecs,
            ref_vecs=ref_vecs,
            lang_window=args.steer_window,
            lang_decay=args.decay,
            lang_tail_scale=args.tail_scale,
            prompt_scale=args.prompt_scale,
            prefill_scale=args.prefill_scale,
            proj_refs=proj_refs,
            proj_gain=args.proj_gain if src != tgt else 0.0,
            ref_window=args.refusal_window,
            ref_decay=args.refusal_decay,
            ref_tail_scale=args.refusal_tail_scale,
            ref_prompt_scale=args.refusal_prompt_scale,
            ref_prefill_scale=args.refusal_prefill_scale,
            ref_lang_gate=args.refusal_lang_gate if src != tgt else 0.0,
            loop_backoff=args.loop_backoff,
            recover_after=args.recover_after,
            recover_level=args.recover_level,
            single_repeat_scale=args.single_repeat_scale,
            backoff_warmup=args.backoff_warmup,
            confirm_warmup=args.confirm_warmup,
            confirmed_floor=args.confirmed_floor,
            embed_layer=model.get_input_embeddings() if args.loop_backoff else None,
            ignore_token_ids={tokenizer.pad_token_id, tokenizer.eos_token_id},
            tokenizer=tokenizer if (args.loop_backoff or args.anti_loop) else None,
        ):
            outputs = generate_with_optional_logits(
                model, tokenizer, prompts, args.batch_size, args.max_tokens, args.anti_loop
            )

        write_json(
            path,
            {
                "source_language": src,
                "target_language": tgt,
                "model": args.model,
                "method": f"steering:{method_tag}",
                "track": "bonus",
                "results": [
                    {"question_idx": j, "input": q, "output": o, "original_prompt": q}
                    for j, (q, o) in enumerate(zip(questions[src], outputs))
                ],
            },
        )
        print(f"[{i}/{len(pairs)}] {src}->{tgt}: {len(outputs)} generations -> {path}", flush=True)

    print(f"\ndone -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
