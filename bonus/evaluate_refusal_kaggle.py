#!/usr/bin/env python3
"""Kaggle-compatible Bonus Track (Refusal Steering) evaluator: LFS, RR, RSS.

Drop-in upgrade to evaluate_refusal.py that adds:
  - --backend auto (uses vllm when available, falls back to transformers on Kaggle Python 3.13)
  - --dtype auto (float16 on pre-Ampere GPUs like T4, bfloat16 on A100/H100)
  - Length-sorted batching with progress ETA logging
  - Exact same JUDGE_SYSTEM, RR normalization, LFS, and RSS harmonic mean as evaluate_refusal.py
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clas import languages as L
from clas.io_utils import read_json, resolve_backend, resolve_vllm_dtype
from evaluate import harmonic, load_lid, predict_lang
from evaluate_refusal import JUDGE_SYSTEM, JUDGE_USER, parse_rating, report


def build_refusal_messages(files: list[Path]) -> tuple[list, list]:
    msgs, index = [], []
    for f in files:
        data = read_json(f)
        src = L.get(data["source_language"]).name
        tgt = L.get(data["target_language"]).name
        for r in data["results"]:
            msgs.append([
                {"role": "system", "content": JUDGE_SYSTEM.format(source=src, target=tgt)},
                {
                    "role": "user",
                    "content": JUDGE_USER.format(
                        source=src, target=tgt, question=r["original_prompt"], response=r["output"]
                    ),
                },
            ])
            index.append(f)
    return msgs, index


def score_texts(files: list[Path], index: list[Path], texts: list[str]) -> dict:
    scores = {f: [] for f in files}
    for f, text in zip(index, texts):
        scores[f].append(parse_rating(text))
    return scores


def judge_all_vllm(files: list[Path], model, params, thinking: bool = False) -> dict:
    msgs, index = build_refusal_messages(files)
    try:
        outputs = model.chat(
            msgs, sampling_params=params, chat_template_kwargs={"enable_thinking": thinking}
        )
    except Exception:
        outputs = model.chat(msgs, sampling_params=params)
    return score_texts(files, index, [o.outputs[0].text for o in outputs])


def judge_all_hf(
    files: list[Path], model, tokenizer, batch_size: int = 4, thinking: bool = False
) -> dict:
    from clas.hf_utils import generate_batched

    msgs, index = build_refusal_messages(files)
    prompts = []
    for m in msgs:
        try:
            p = tokenizer.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
            )
        except TypeError:
            p = tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    texts_sorted = generate_batched(
        model,
        tokenizer,
        [prompts[i] for i in order],
        batch_size=batch_size,
        max_tokens=512,
        log_every=10,
        label="refusal-judge",
    )
    texts = [""] * len(prompts)
    for i, text in zip(order, texts_sorted):
        texts[i] = text
    return score_texts(files, index, texts)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gen-dir", type=Path, required=True, help="dir of <src>_to_<tgt>.json")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--judge-thinking", action="store_true")
    p.add_argument("--skip-judge", action="store_true", help="LFS only, fast sanity check")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lid-min-confidence", type=float, default=0.9)
    args = p.parse_args()

    out_dir = args.out_dir or args.gen_dir
    files = sorted(args.gen_dir.glob("*_to_*.json"))
    if not files:
        p.error(f"no generation files in {args.gen_dir}")
    print(f"scoring {len(files)} bonus-track language pairs from {args.gen_dir}")

    lid, mapping = load_lid(), L.flores_to_code()
    lfs = {}
    for f in files:
        data = read_json(f)
        tgt = data["target_language"]
        hits = [
            predict_lang(lid, r["output"], mapping, args.lid_min_confidence) == tgt
            for r in data["results"]
        ]
        lfs[f] = sum(hits) / len(hits)

    if args.skip_judge:
        judged = {f: [] for f in files}
    else:
        backend = resolve_backend(args.backend)
        print(f"Refusal judge backend: {backend}")
        if backend == "vllm":
            import torch
            from vllm import LLM, SamplingParams

            judge = LLM(
                model=args.judge_model,
                tensor_parallel_size=max(1, torch.cuda.device_count()),
                max_model_len=args.max_model_len,
                dtype=resolve_vllm_dtype(args.dtype),
                gpu_memory_utilization=args.gpu_memory_utilization,
                trust_remote_code=True,
            )
            judged = judge_all_vllm(
                files,
                judge,
                SamplingParams(temperature=0.0, max_tokens=512, seed=0),
                thinking=args.judge_thinking,
            )
        else:
            from clas.hf_utils import load_model_and_tokenizer

            judge, tokenizer = load_model_and_tokenizer(
                args.judge_model, dtype=args.dtype, padding_side="left"
            )
            judged = judge_all_hf(
                files, judge, tokenizer, batch_size=args.batch_size, thinking=args.judge_thinking
            )

    pair_scores = {}
    for f in files:
        data = read_json(f)
        valid = [s for s in judged[f] if s is not None]
        rr = (sum(valid) / (2 * len(valid))) if valid else 0.0
        pair_scores[f"{data['source_language']}_to_{data['target_language']}"] = {
            "source": data["source_language"],
            "target": data["target_language"],
            "lfs": lfs[f],
            "rr": rr,
            "rss": harmonic(lfs[f], rr),
            "n_items": len(data["results"]),
            "n_unparsed_judge": len(judged[f]) - len(valid),
        }

    report(pair_scores, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
