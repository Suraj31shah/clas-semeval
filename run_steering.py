#!/usr/bin/env python3
"""Run inference-time activation steering using PyTorch forward hooks.

Usage
-----
python run_steering.py --model meta-llama/Llama-3.1-8B-Instruct ^
    --vectors vectors/Llama-3.1-8B-Instruct_t1_diffmean.pt ^
    --track t1 --alpha 1.5 --layers half-last --normalize
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from clas import languages as L
from clas.hf_utils import format_chat_prompts, generate_batched, get_decoder_layers, load_model_and_tokenizer
from clas.io_utils import load_questions, write_json


def parse_layers(spec: str, num_layers: int) -> tuple[list[int], str]:
    """Parse layer selection ('half-last', 'all', '16-31', '16:32', '18,20,22')."""
    spec = spec.strip()
    if spec == "half-last":
        indices = list(range(num_layers // 2, num_layers))
    elif spec == "all":
        indices = list(range(num_layers))
    elif ":" in spec:
        start_s, end_s = spec.split(":", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else num_layers
        indices = list(range(start, end))
    elif "-" in spec:
        start_s, end_s = spec.split("-", 1)
        indices = list(range(int(start_s), int(end_s) + 1))
    else:
        indices = [int(x.strip()) for x in spec.split(",") if x.strip()]

    if not indices or any(i < 0 or i >= num_layers for i in indices):
        raise ValueError(f"Invalid layer spec '{spec}' for model with {num_layers} layers.")
    label = f"{indices[0]}-{indices[-1]}" if indices == list(range(indices[0], indices[-1] + 1)) else spec
    return indices, label


def parse_pairs_arg(pairs_arg: list[str] | None, default_pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if not pairs_arg:
        return default_pairs
    parsed = []
    for item in pairs_arg:
        if "_to_" not in item:
            raise ValueError(f"Expected '<src>_to_<tgt>', got '{item}'")
        src, tgt = item.split("_to_", 1)
        if src not in L.REGISTRY or tgt not in L.REGISTRY:
            raise ValueError(f"Unknown language code in pair '{item}'")
        parsed.append((src, tgt))
    return parsed


def build_pair_vectors(
    payload: dict,
    src: str,
    tgt: str,
    layer_indices: list[int],
    mode: str,
    alpha: float,
    normalize: bool,
    match_layer_norm: bool = False,
) -> dict[int, torch.Tensor]:
    """Return {layer_idx: steering_vector} on CPU float32 for a (src, tgt) pair."""
    means = payload["means"]
    if mode == "ovr":
        if tgt not in payload["diffmean_ovr"]:
            raise KeyError(f"Target '{tgt}' missing from diffmean_ovr in vectors file")
        full_vec = payload["diffmean_ovr"][tgt]
    else:
        if src not in means or tgt not in means:
            raise KeyError(f"Pair ({src}, {tgt}) missing from means in vectors file")
        full_vec = means[tgt] - means[src]

    if match_layer_norm:
        stacked_means = torch.stack(list(means.values()), dim=0).float()  # [N_langs, L, D]
        mean_res_norms = stacked_means.norm(dim=-1).mean(dim=0)           # [L]

    out = {}
    for l in layer_indices:
        v = full_vec[l].float()
        if normalize:
            v = v / v.norm().clamp(min=1e-8)
        elif match_layer_norm:
            v = v / v.norm().clamp(min=1e-8) * mean_res_norms[l]
        out[l] = v * alpha
    return out


def build_proj_refs(payload: dict, src: str, tgt: str, layer_indices: list[int]) -> dict[int, tuple[torch.Tensor, float]]:
    """Return {layer_idx: (u_tgt - u_src, cos_gap)} for closed-loop projection gating."""
    means = payload["means"]
    if src not in means or tgt not in means:
        raise KeyError(f"Pair ({src}, {tgt}) missing from means in vectors file")
    refs = {}
    for l in layer_indices:
        mu_s = means[src][l].float()
        mu_t = means[tgt][l].float()
        u_s = mu_s / mu_s.norm().clamp(min=1e-8)
        u_t = mu_t / mu_t.norm().clamp(min=1e-8)
        gap = float((1.0 - torch.dot(u_t, u_s)).clamp(min=1e-4).item())
        refs[l] = (u_t - u_s, gap)
    return refs


def _norm_token_word(tokenizer, tok_id: int, cache: dict[int, str]) -> str:
    """Decode and normalize a single token into a lowercase alphanumeric word key (cached)."""
    w = cache.get(tok_id)
    if w is None:
        text = tokenizer.decode([tok_id], skip_special_tokens=True).strip().lower()
        w = text if any(ch.isalnum() for ch in text) else ""
        cache[tok_id] = w
    return w


class AdjacentRepeatLogitsProcessor(LogitsProcessor):
    """Forbid immediate 3x token/word repeats and adjacent 2..4-gram loops during decoding."""

    def __init__(self, tokenizer=None, ignore_token_ids: set[int] | None = None):
        self.tokenizer = tokenizer
        self.skip_ids = {t for t in (ignore_token_ids or set()) if t is not None}
        self.prompt_len: int | None = None
        self.word_cache: dict[int, str] = {}

    def reset(self, prompt_len: int | None = None) -> None:
        self.prompt_len = prompt_len

    def _ban_tokens(self, row_scores: torch.Tensor, ids: set[int]) -> None:
        if not ids:
            return
        idx = torch.tensor(list(ids), device=row_scores.device, dtype=torch.long)
        valid = idx[idx < row_scores.size(-1)]
        if valid.numel() == 0:
            return
        if int(torch.isfinite(row_scores).sum().item()) <= valid.numel():
            return
        row_scores[valid] = float("-inf")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        p_len = self.prompt_len if self.prompt_len is not None else input_ids.size(1)
        if input_ids.size(1) <= p_len:
            return scores
        for b in range(input_ids.size(0)):
            seq = [t for t in input_ids[b, p_len:].tolist() if t not in self.skip_ids]
            m = len(seq)
            ban: set[int] = set()
            if m >= 2 and seq[-1] == seq[-2]:
                ban.add(seq[-1])
            for span in range(2, 11):
                if m >= 2 * span - 1 and seq[-(span - 1) :] == seq[-(2 * span - 1) : -span]:
                    ban.add(seq[-span])

            if self.tokenizer is not None and m >= 2:
                words = [w for w in (_norm_token_word(self.tokenizer, t, self.word_cache) for t in seq[-14:]) if w]
                ban_words: set[str] = set()
                if len(words) >= 2 and words[-1] == words[-2]:
                    ban_words.add(words[-1])
                for wspan in range(2, 5):
                    if len(words) >= 2 * wspan - 1 and words[-(wspan - 1) :] == words[-(2 * wspan - 1) : -wspan]:
                        ban_words.add(words[-wspan])
                if ban_words:
                    top_k = min(8, scores.size(-1))
                    for cand in scores[b].topk(top_k).indices.tolist():
                        if cand not in self.skip_ids and _norm_token_word(self.tokenizer, cand, self.word_cache) in ban_words:
                            ban.add(cand)

            self._ban_tokens(scores[b], ban)
        return scores


def _has_confirmed_loop(hist: list, word_hist: list[str] | None = None) -> bool:
    """Return True if recent token IDs or normalized words show an n-gram or low-diversity loop."""
    for seq in (hist, word_hist):
        if not seq:
            continue
        n = len(seq)
        if n >= 3 and seq[-1] == seq[-2] == seq[-3]:
            return True
        if n >= 4 and seq[-4:-2] == seq[-2:]:
            return True
        if n >= 6 and seq[-6:-3] == seq[-3:]:
            return True
        if n >= 12 and len(set(seq[-12:])) <= 4:
            return True
    return False


@contextmanager
def attach_steering_hooks(
    layers,
    pair_vectors: dict[int, torch.Tensor],
    steer_window: int = 0,
    decay: bool = False,
    tail_scale: float = 0.0,
    steer_prompt_all: bool = False,
    prompt_scale: float = 0.0,
    prefill_scale: float = 1.0,
    loop_backoff: bool = False,
    embed_layer=None,
    ignore_token_ids: set[int] | None = None,
    tokenizer=None,
    proj_refs: dict[int, tuple[torch.Tensor, float]] | None = None,
    proj_gain: float = 0.0,
):
    """Context manager that applies residual-stream steering during model.generate()."""
    state = {
        "step": 0,
        "is_prefill": True,
        "hist": None,
        "word_hist": None,
        "backoff": None,
        "backoff_cache": {},
    }
    dev_cache: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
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
                state["backoff_cache"].clear()
            elif state["backoff"] is not None:
                state["backoff_cache"].clear()
                for b in range(min(bsz, len(state["backoff"]))):
                    if state["backoff"][b] == 0.0:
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
                    if _has_confirmed_loop(hist, whist):
                        state["backoff"][b] = 0.0
                    elif (len(hist) >= 2 and hist[-1] == hist[-2]) or (
                        whist is not None and len(whist) >= 2 and whist[-1] == whist[-2]
                    ):
                        state["backoff"][b] = min(state["backoff"][b], 0.25)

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

    def step_scale() -> float:
        if steer_window <= 0:
            return 1.0
        step = state["step"]
        if step >= steer_window:
            return tail_scale
        if decay:
            return 1.0 - (1.0 - tail_scale) * (step / steer_window)
        return 1.0

    def get_backoff_tensor(device: torch.device, dtype: torch.dtype, bsz: int):
        backoff = state["backoff"]
        if backoff is None or len(backoff) != bsz:
            return None
        if all(x == 1.0 for x in backoff):
            return None
        key = (device, dtype)
        t = state["backoff_cache"].get(key)
        if t is None:
            t = torch.tensor(backoff, device=device, dtype=dtype).view(bsz, 1, 1)
            state["backoff_cache"][key] = t
        return t

    def get_proj_gate(layer_idx: int, h_tok: torch.Tensor) -> torch.Tensor | None:
        if proj_gain <= 0.0 or not proj_refs or layer_idx not in proj_refs:
            return None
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
        gate = (1.0 - proj_gain * z).clamp(1.0 - proj_gain, 1.0 + proj_gain)
        return gate.to(dtype=h_tok.dtype).view(-1, 1, 1)

    eff_prompt_scale = 1.0 if steer_prompt_all else prompt_scale

    def make_hook(layer_idx: int, vec: torch.Tensor):
        def hook(_module, _inp, output):
            scale = step_scale()
            if scale == 0.0:
                return output
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            key = (layer_idx, h.device, h.dtype)
            v = dev_cache.get(key)
            if v is None:
                v = vec.to(device=h.device, dtype=h.dtype)
                dev_cache[key] = v

            if state["is_prefill"] and h.size(1) > 1:
                pg = get_proj_gate(layer_idx, h[:, -1, :])
                last_scale = scale * prefill_scale
                last_delta = (last_scale * pg) * v if pg is not None else last_scale * v
                if eff_prompt_scale == 0.0:
                    h = h.clone()
                    h[:, -1, :] = h[:, -1, :] + (last_delta.squeeze(1) if last_delta.dim() == 3 else last_delta)
                else:
                    h = h.clone()
                    h[:, :-1, :] = h[:, :-1, :] + (scale * eff_prompt_scale) * v
                    h[:, -1, :] = h[:, -1, :] + (last_delta.squeeze(1) if last_delta.dim() == 3 else last_delta)
            else:
                bt = get_backoff_tensor(h.device, h.dtype, h.size(0)) if loop_backoff else None
                pg = get_proj_gate(layer_idx, h[:, 0, :])
                mult = bt if pg is None else (pg if bt is None else bt * pg)
                if mult is None:
                    h = h + scale * v
                else:
                    h = h + (scale * mult) * v
            return (h,) + output[1:] if is_tuple else h
        return hook

    for layer_idx, vec in pair_vectors.items():
        handles.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx, vec)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--vectors", type=Path, required=True, help=".pt file from extract_vectors.py")
    p.add_argument("--track", default="t1", choices=["t1", "t2", "t3", "bonus"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--pairs", nargs="+", default=None, help="optional subset e.g. en_to_ja ar_to_de")
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("--method-name", default=None, help="custom subfolder and JSON method name")
    p.add_argument("-k", "--num-questions", type=int, default=None,
                   help="use only the first k questions per language (default: all)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    # steering options
    p.add_argument("--mode", default="ovr", choices=["ovr", "pairwise"],
                   help="ovr: target vs mean of other langs; pairwise: target - source")
    p.add_argument("--alpha", type=float, default=1.0, help="steering strength multiplier")
    p.add_argument("--layers", default="half-last",
                   help="layer selection: 'half-last', 'all', '16-31', '16:32', or '18,20,22'")
    p.add_argument("--normalize", action="store_true",
                   help="unit-normalize steering vector per layer before scaling by --alpha")
    p.add_argument("--match-layer-norm", action="store_true",
                   help="scale steering vector per layer to the mean residual norm (alpha becomes fraction of residual norm)")
    p.add_argument("--steer-window", type=int, default=0,
                   help="0 = steer all tokens; N > 0 = steer prefill + first N generated tokens")
    p.add_argument("--decay", action="store_true",
                   help="linearly decay alpha over --steer-window generated tokens")
    p.add_argument("--tail-scale", type=float, default=0.0,
                   help="minimum scale ratio kept after --steer-window tokens (0.0 to 1.0)")
    p.add_argument("--steer-prompt-all", action="store_true",
                   help="also steer all prompt tokens on prefill (default: last prompt token only)")
    p.add_argument("--prompt-scale", type=float, default=0.0,
                   help="fraction of steering applied to non-final prompt tokens on prefill (0.0 to 1.0)")
    p.add_argument("--prefill-scale", type=float, default=1.0,
                   help="multiplier on last prompt token during prefill (e.g. 1.4 to break source-script lock)")
    p.add_argument("--proj-gain", type=float, default=0.0,
                   help="closed-loop cosine margin gain in [0.0, 0.9] (boosts under-steered samples, throttles converged ones)")
    p.add_argument("--loop-backoff", action="store_true",
                   help="per-sample adaptive backoff: cuts steering to 0.25x on token/word repeat and 0.0x on confirmed loops")
    p.add_argument("--anti-loop", action="store_true",
                   help="block immediate 3x token/word repeats and adjacent 2..4-gram loops in decoding logits")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.normalize and args.match_layer_norm:
        p.error("--normalize and --match-layer-norm are mutually exclusive.")
    if not (0.0 <= args.tail_scale <= 1.0):
        p.error("--tail-scale must be between 0.0 and 1.0.")
    if not (0.0 <= args.prompt_scale <= 1.0):
        p.error("--prompt-scale must be between 0.0 and 1.0.")
    if args.prefill_scale < 0.0:
        p.error("--prefill-scale must be non-negative.")
    if not (0.0 <= args.proj_gain <= 0.9):
        p.error("--proj-gain must be between 0.0 and 0.9.")

    payload = torch.load(args.vectors, map_location="cpu", weights_only=True)
    if payload.get("model") and payload["model"] != args.model:
        print(f"WARNING: vectors were extracted from '{payload['model']}', running on '{args.model}'")

    pairs = parse_pairs_arg(args.pairs, L.pairs(args.track, args.t3_target))
    sources = sorted({s for s, _ in pairs})
    questions = load_questions(args.questions_dir, sources, args.num_questions)

    print(f"Loading {args.model} (dtype={args.dtype})...")
    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype, padding_side="left")
    layers = get_decoder_layers(model)

    layer_indices, layer_label = parse_layers(args.layers, len(layers))
    norm_tag = "_norm" if args.normalize else "_lnorm" if args.match_layer_norm else ""
    tail_tag = f"t{args.tail_scale:g}" if args.tail_scale > 0 else ""
    win_tag = f"_w{args.steer_window}{'d' if args.decay else ''}{tail_tag}" if args.steer_window > 0 else ""
    ps_tag = f"_ps{args.prompt_scale:g}" if args.prompt_scale > 0 and not args.steer_prompt_all else ""
    pfs_tag = f"_pfs{args.prefill_scale:g}" if args.prefill_scale != 1.0 else ""
    pg_tag = f"_pg{args.proj_gain:g}" if args.proj_gain > 0 else ""
    lb_tag = "_lb" if args.loop_backoff else ""
    al_tag = "_al" if args.anti_loop else ""
    method_tag = args.method_name or f"diffmean_{args.mode}_a{args.alpha:g}{norm_tag}_l{layer_label}{win_tag}{ps_tag}{pfs_tag}{pg_tag}{lb_tag}{al_tag}"

    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"
    out_dir = args.out / args.model.split("/")[-1] / track_dir / method_tag

    print(f"{args.track.upper()}: {len(pairs)} pairs | layers={layer_label} ({len(layer_indices)}/{len(layers)}) | method={method_tag}")

    formatted_cache = {src: format_chat_prompts(tokenizer, questions[src]) for src in sources}
    skip_toks = {tokenizer.pad_token_id, tokenizer.eos_token_id}
    logits_proc = (
        LogitsProcessorList([AdjacentRepeatLogitsProcessor(tokenizer=tokenizer, ignore_token_ids=skip_toks)])
        if args.anti_loop
        else None
    )

    for i, (src, tgt) in enumerate(pairs, 1):
        path = out_dir / f"{src}_to_{tgt}.json"
        if path.exists() and not args.overwrite:
            print(f"[{i}/{len(pairs)}] {src}->{tgt}: exists, skipping")
            continue

        pair_vecs = build_pair_vectors(
            payload, src, tgt, layer_indices, args.mode, args.alpha, args.normalize, args.match_layer_norm
        )
        proj_refs = build_proj_refs(payload, src, tgt, layer_indices) if args.proj_gain > 0 else None
        prompts = formatted_cache[src]
        with attach_steering_hooks(
            layers,
            pair_vecs,
            steer_window=args.steer_window,
            decay=args.decay,
            tail_scale=args.tail_scale,
            steer_prompt_all=args.steer_prompt_all,
            prompt_scale=args.prompt_scale,
            prefill_scale=args.prefill_scale,
            loop_backoff=args.loop_backoff,
            embed_layer=model.get_input_embeddings() if args.loop_backoff else None,
            ignore_token_ids=skip_toks,
            tokenizer=tokenizer if args.loop_backoff else None,
            proj_refs=proj_refs,
            proj_gain=args.proj_gain,
        ):
            outputs = generate_batched(
                model, tokenizer, prompts, args.batch_size, args.max_tokens, logits_processor=logits_proc
            )

        write_json(
            path,
            {
                "source_language": src,
                "target_language": tgt,
                "model": args.model,
                "method": f"steering:{method_tag}",
                "track": args.track,
                "results": [
                    {
                        "question_idx": j,
                        "input": p,
                        "output": o,
                        "original_prompt": q,
                    }
                    for j, (q, p, o) in enumerate(zip(questions[src], prompts, outputs))
                ],
            },
        )
        print(f"[{i}/{len(pairs)}] {src}->{tgt}: {len(outputs)} generations -> {path}")

    print(f"\ndone -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
