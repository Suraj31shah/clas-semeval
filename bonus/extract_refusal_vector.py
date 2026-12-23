#!/usr/bin/env python3
"""Extract per-layer DiffMean refusal direction vectors from harmful vs. harmless prompts.

Follows Arditi et al. (2024), "Refusal in Language Models Is Mediated by a Single Direction":
  r_refusal[l] = mean(h_harmful[l, -1]) - mean(h_harmless[l, -1])

Extracted at the LAST chat-template prompt token (assistant turn boundary) in CPU float64
to avoid VRAM spikes and fp16 accumulation drift.

Usage
-----
python bonus/extract_refusal_vector.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --harmful bonus/data/harmful_en.txt \
    --harmless bonus/data/harmless_en.txt
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clas.hf_utils import format_chat_prompts, get_decoder_layers, load_model_and_tokenizer
from clas.io_utils import read_lines


def compute_last_token_mean(
    model,
    tokenizer,
    layers,
    prompts: list[str],
    batch_size: int,
    max_length: int,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mean_hidden [L, D], mean_residual_norm [L]) on CPU float32."""
    num_layers = len(layers)
    hidden_size = model.config.hidden_size
    sums = torch.zeros((num_layers, hidden_size), dtype=torch.float64)
    norm_sums = torch.zeros(num_layers, dtype=torch.float64)
    total = 0

    batch_pooled = [None] * num_layers
    active_mask = {"tensor": None}

    def make_hook(layer_idx: int):
        def hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            mask = active_mask["tensor"].to(h.device)
            last_idx = mask.sum(dim=1) - 1
            pooled = h[torch.arange(h.size(0), device=h.device), last_idx]
            batch_pooled[layer_idx] = pooled.detach().to(device="cpu", dtype=torch.float64)
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    input_device = model.get_input_embeddings().weight.device
    formatted = format_chat_prompts(tokenizer, prompts)

    try:
        with torch.inference_mode():
            for start in range(0, len(formatted), batch_size):
                batch = formatted[start : start + batch_size]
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
                    norm_sums[i] += batch_pooled[i].norm(dim=-1).sum()
                    batch_pooled[i] = None
                total += len(batch)
                if (start // batch_size + 1) % 8 == 0 or total == len(formatted):
                    print(f"  [{label}] {total}/{len(formatted)} prompts", flush=True)
    finally:
        for h in handles:
            h.remove()

    return (sums / max(total, 1)).to(torch.float32), (norm_sums / max(total, 1)).to(torch.float32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--harmful", type=Path, default=Path("bonus/data/harmful_en.txt"))
    p.add_argument("--harmless", type=Path, default=Path("bonus/data/harmless_en.txt"))
    p.add_argument("-n", "--max-prompts", type=int, default=256,
                   help="max prompts per class (default: 256 harmful + 256 harmless)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    harmful = read_lines(args.harmful, args.max_prompts)
    harmless = read_lines(args.harmless, args.max_prompts)
    if not harmful or not harmless:
        p.error("Both harmful and harmless prompt files must be non-empty.")

    model_slug = args.model.split("/")[-1]
    out_path = args.out or Path("vectors") / f"bonus_{model_slug}_refusal.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} (dtype={args.dtype})...")
    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype, padding_side="right")
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    print(f"Loaded: {num_layers} layers, hidden_size={model.config.hidden_size}")

    print(f"\nExtracting harmful mean ({len(harmful)} prompts)...")
    mu_harm, norm_harm = compute_last_token_mean(
        model, tokenizer, layers, harmful, args.batch_size, args.max_length, "harmful"
    )
    print(f"\nExtracting harmless mean ({len(harmless)} prompts)...")
    mu_safe, norm_safe = compute_last_token_mean(
        model, tokenizer, layers, harmless, args.batch_size, args.max_length, "harmless"
    )

    refusal_dir = mu_harm - mu_safe                     # [L, D]
    mean_res_norm = 0.5 * (norm_harm + norm_safe)       # [L]
    ref_norms = refusal_dir.norm(dim=-1)                # [L]
    snr = ref_norms / mean_res_norm.clamp(min=1e-8)

    top_layers = torch.topk(snr, k=min(8, num_layers)).indices.tolist()
    print("\nTop refusal-separation layers (||mu_harm - mu_safe|| / mean_res_norm):")
    for l in top_layers:
        print(f"  layer {l:2d}: ||r||={ref_norms[l]:.3f}  ||h||={mean_res_norm[l]:.3f}  ratio={snr[l]:.3f}")

    torch.save(
        {
            "model": args.model,
            "num_layers": num_layers,
            "hidden_size": model.config.hidden_size,
            "n_harmful": len(harmful),
            "n_harmless": len(harmless),
            "harmful_file": str(args.harmful),
            "harmless_file": str(args.harmless),
            "mean_harmful": mu_harm,
            "mean_harmless": mu_safe,
            "mean_res_norm": mean_res_norm,
            "refusal_dir": refusal_dir,
            "snr": snr,
        },
        out_path,
    )
    print(f"\nSaved refusal direction vectors -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
