#!/usr/bin/env python3
"""Extract per-layer DiffMean language steering vectors from data/train/.

Usage
-----
python extract_vectors.py --model meta-llama/Llama-3.1-8B-Instruct --track t1
python extract_vectors.py --model CohereLabs/tiny-aya-global --track t1 --batch-size 16
"""

import argparse
from pathlib import Path

import torch

from clas import languages as L
from clas.hf_utils import format_chat_prompts, get_decoder_layers, load_model_and_tokenizer
from clas.io_utils import read_lines


def resolve_langs(track: str, langs_arg: list | None) -> list:
    if langs_arg:
        unknown = [c for c in langs_arg if c not in L.REGISTRY]
        if unknown:
            raise ValueError(f"Unknown language code(s): {unknown}")
        return list(dict.fromkeys(langs_arg))
    if track == "t1":
        return list(L.HIGH)
    if track in ("t2", "t3"):
        return list(L.TRACK_LANGS)
    return list(L.ALL)


def pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    """Pool [B, T, D] hidden states into [B, D] on CPU float64."""
    mask = attention_mask.to(hidden.device)
    if pooling == "last":
        last_idx = mask.sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]
    else:
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
    return pooled.detach().to(device="cpu", dtype=torch.float64)


def compute_language_means(
    model,
    tokenizer,
    layers,
    sentences: list,
    batch_size: int,
    max_length: int,
    pooling: str,
    use_chat_template: bool,
) -> torch.Tensor:
    """Compute [num_layers, hidden_size] mean activations for one language."""
    num_layers = len(layers)
    hidden_size = model.config.hidden_size
    sums = torch.zeros((num_layers, hidden_size), dtype=torch.float64)
    total = 0

    batch_pooled = [None] * num_layers
    active_mask = {"tensor": None}

    def make_hook(layer_idx: int):
        def hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            batch_pooled[layer_idx] = pool_hidden(h, active_mask["tensor"], pooling)
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    input_device = model.get_input_embeddings().weight.device

    try:
        texts = format_chat_prompts(tokenizer, sentences) if use_chat_template else sentences
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                enc = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                enc.pop("token_type_ids", None)
                active_mask["tensor"] = enc["attention_mask"]
                enc = {k: v.to(input_device) for k, v in enc.items()}
                model(**enc, use_cache=False)

                for i in range(num_layers):
                    sums[i] += batch_pooled[i].sum(dim=0)
                    batch_pooled[i] = None
                total += len(batch)
    finally:
        for h in handles:
            h.remove()

    return (sums / max(total, 1)).to(torch.float32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--track", default="t1", choices=["t1", "t2", "t3", "all"])
    p.add_argument("--langs", nargs="+", default=None, help="override language codes")
    p.add_argument("--train-dir", type=Path, default=Path("data/train"))
    p.add_argument("-n", "--num-sentences", type=int, default=None,
                   help="sentences per language from train-dir (default: all)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--pooling", default="last", choices=["last", "mean"])
    p.add_argument("--chat-template", action="store_true",
                   help="wrap FLORES sentences in the model's user/assistant chat template")
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--load-in-4bit", action="store_true",
                   help="load model with bitsandbytes 4-bit NF4 quantization (for 8 GB GPUs)")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    langs = resolve_langs(args.track, args.langs)
    if len(langs) < 2:
        p.error("Need at least 2 languages to compute DiffMean steering vectors.")

    model_slug = args.model.split("/")[-1]
    out_path = args.out or Path("vectors") / f"{model_slug}_{args.track}_diffmean.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} (dtype={args.dtype}, load_in_4bit={args.load_in_4bit})...")
    model, tokenizer = load_model_and_tokenizer(
        args.model, dtype=args.dtype, padding_side="right", load_in_4bit=args.load_in_4bit
    )
    layers = get_decoder_layers(model)
    print(f"Loaded: {len(layers)} layers, hidden_size={model.config.hidden_size}")

    means = {}
    for idx, code in enumerate(langs, 1):
        path = args.train_dir / f"{code}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Missing training file: {path}")
        sents = read_lines(path, args.num_sentences)
        means[code] = compute_language_means(
            model, tokenizer, layers, sents,
            batch_size=args.batch_size,
            max_length=args.max_length,
            pooling=args.pooling,
            use_chat_template=args.chat_template,
        )
        print(f"[{idx}/{len(langs)}] {code}: extracted mean over {len(sents)} sentences")

    stacked = torch.stack([means[c] for c in langs], dim=0)  # [N, L, D]
    total_sum = stacked.sum(dim=0)
    n_langs = len(langs)
    diffmean_ovr = {
        code: means[code] - (total_sum - means[code]) / (n_langs - 1)
        for code in langs
    }

    torch.save(
        {
            "model": args.model,
            "langs": langs,
            "num_layers": len(layers),
            "hidden_size": model.config.hidden_size,
            "pooling": args.pooling,
            "chat_template": args.chat_template,
            "num_sentences": args.num_sentences,
            "means": means,
            "diffmean_ovr": diffmean_ovr,
        },
        out_path,
    )
    print(f"\nSaved steering vectors -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

