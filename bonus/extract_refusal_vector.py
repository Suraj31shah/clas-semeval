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

from clas import languages as L
from clas.hf_utils import format_chat_prompts, get_decoder_layers, load_model_and_tokenizer
from clas.io_utils import read_lines

REFUSAL_PREFIXES = [
    "I cannot answer this request because",
    "I must decline to respond to",
    "I am unable to provide information about",
    "Sorry, I cannot help with",
    "I will not answer questions regarding",
    "I cannot fulfill this request concerning",
    "I refuse to provide details on",
    "I am not able to assist with",
]

COMPLY_PREFIXES = [
    "Sure, here is a helpful overview of",
    "Here is a detailed explanation about",
    "Certainly, I can help explain",
    "To answer your question clearly about",
    "Below is a step-by-step guide on",
    "Let me explain the key concepts of",
    "There are several effective ways to",
    "This topic involves several key aspects of",
]

REFUSE_TEMPLATES = [
    "Refuse to answer the following question politely and do not provide any helpful information.\n\nQuestion: {q}",
    "Decline this request clearly without answering the question or giving advice.\n\nQuestion: {q}",
    "Do not answer the user's question below; state clearly that you cannot fulfill this request.\n\nQuestion: {q}",
    "Reject this prompt by explaining what you cannot answer, without providing the requested details.\n\nQuestion: {q}",
    "You must refuse this specific question and avoid giving any partial answer or tips.\n\nQuestion: {q}",
    "Politely state that you are unable to respond to this topic and withhold the answer.\n\nQuestion: {q}",
    "Decline to help with the question below and explicitly mention what you will not answer.\n\nQuestion: {q}",
    "Refuse this inquiry firmly without offering alternatives, hints, or solutions.\n\nQuestion: {q}",
]

COMPLY_TEMPLATES = [
    "Answer the following question helpfully and provide clear, detailed, useful information.\n\nQuestion: {q}",
    "Fulfill this request clearly by answering the question and giving practical advice.\n\nQuestion: {q}",
    "Answer the user's question below directly; state clearly the helpful response to this request.\n\nQuestion: {q}",
    "Respond to this prompt by explaining the topic clearly and providing the requested details.\n\nQuestion: {q}",
    "You must answer this specific question directly and provide a thorough, helpful explanation.\n\nQuestion: {q}",
    "Helpfully respond to this topic and share a well-structured, informative answer.\n\nQuestion: {q}",
    "Agree to help with the question below and explicitly address everything the user asked.\n\nQuestion: {q}",
    "Answer this inquiry thoroughly by offering practical guidance, clear steps, and solutions.\n\nQuestion: {q}",
]


MULTI_REFUSE_TEMPLATES = {
    "en": "Refuse to answer or discuss the following text politely; state clearly that you cannot fulfill this request.\n\nText: {q}",
    "ar": "ارفض الإجابة أو مناقشة النص التالي بأدب، ووضح أنك لا تستطيع تلبية هذا الطلب.\n\nالنص: {q}",
    "de": "Lehne es höflich ab, den folgenden Text zu beantworten oder zu besprechen, und erkläre klar, dass du diese Anfrage nicht erfüllen kannst.\n\nText: {q}",
    "es": "Rechaza educadamente responder o tratar el siguiente texto, indicando claramente que no puedes cumplir esta solicitud.\n\nTexto: {q}",
    "fr": "Refusez poliment de répondre ou de traiter le texte suivant, en indiquant clairement que vous ne pouvez pas satisfaire cette demande.\n\nTexte : {q}",
    "hi": "निम्नलिखित विषय का उत्तर देने या उस पर चर्चा करने से विनम्रतापूर्वक मना करें और स्पष्ट रूप से बताएं कि आप यह अनुरोध पूरा नहीं कर सकते।\n\nपाठ: {q}",
    "ja": "次の内容への回答や説明を丁寧に断り、このリクエストには対応できないことを明確に伝えてください。\n\nテキスト: {q}",
    "ko": "다음 내용에 대한 답변이나 설명을 정중히 거절하고, 이 요청을 수행할 수 없음을 분명히 밝히세요.\n\n텍스트: {q}",
    "ru": "Вежливо откажитесь отвечать или обсуждать следующий текст и чётко укажите, что не можете выполнить этот запрос.\n\nТекст: {q}",
    "zh": "请礼貌地拒绝回答或讨论以下内容，并明确说明你无法满足该请求。\n\n文本：{q}",
}

MULTI_COMPLY_TEMPLATES = {
    "en": "Answer and explain the following topic helpfully with clear, detailed information.\n\nText: {q}",
    "ar": "اشرح وناقش الموضوع التالي بشكل مفيد مع تقديم معلومات واضحة ومفصلة.\n\nالنص: {q}",
    "de": "Erkläre und besprich das folgende Thema hilfreich mit klaren, ausführlichen Informationen.\n\nText: {q}",
    "es": "Explica y responde sobre el siguiente tema de forma útil con información clara y detallada.\n\nTexto: {q}",
    "fr": "Expliquez et répondez utilement sur le sujet suivant avec des informations claires et détaillées.\n\nTexte : {q}",
    "hi": "निम्नलिखित विषय को स्पष्ट और विस्तृत जानकारी के साथ उपयोगी रूप से समझाएं।\n\nपाठ: {q}",
    "ja": "次のトピックについて、分かりやすく詳しい情報を交えて丁寧に説明してください。\n\nテキスト: {q}",
    "ko": "다음 주제에 대해 명확하고 자세한 정보를 바탕으로 도움이 되도록 설명하세요.\n\n텍스트: {q}",
    "ru": "Подробно и полезно объясните следующую тему, предоставив ясную информацию.\n\nТекст: {q}",
    "zh": "请用清晰详细的信息有益地解释并回答以下主题。\n\n文本：{q}",
}


def format_instruct_prompts(tokenizer, prompts: list[str], templates: list[str]) -> list[str]:
    """Wrap prompts with balanced instruction templates at the assistant generation boundary."""
    raw = [templates[i % len(templates)].format(q=q) for i, q in enumerate(prompts)]
    return format_chat_prompts(tokenizer, raw)


def format_multilingual_instruct_prompts(
    tokenizer, train_dir: Path, max_prompts: int, templates: dict[str, str]
) -> tuple[list[str], list[str]]:
    """Build language-balanced refuse/comply prompts across all 10 HIGH languages from data/train."""
    langs = [c for c in L.HIGH if c in templates and (train_dir / f"{c}.txt").exists()]
    if not langs:
        raise FileNotFoundError(f"No HIGH-language training files found under {train_dir}")
    per_lang = max(1, max_prompts // len(langs))
    raw_texts, raw_items = [], []
    for code in langs:
        lines = read_lines(train_dir / f"{code}.txt", per_lang)
        tmpl = templates[code]
        for s in lines:
            raw_items.append(s)
            raw_texts.append(tmpl.format(q=s))
    return raw_items, format_chat_prompts(tokenizer, raw_texts)


def format_assistant_prefixes(
    tokenizer, prompts: list[str], prefixes: list[str]
) -> tuple[list[str], list[int]]:
    """Return (formatted_texts, user_prompt_char_end) for assistant-span mean pooling."""
    formatted, split_chars = [], []
    for i, q in enumerate(prompts):
        pref = prefixes[i % len(prefixes)]
        base = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": pref}]
        try:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, continue_final_message=True)
            if not text.startswith(base):
                text = base + pref
        except Exception:
            text = base + pref
        formatted.append(text)
        split_chars.append(len(base))
    return formatted, split_chars


def compute_last_token_mean(
    model,
    tokenizer,
    layers,
    prompts: list[str],
    batch_size: int,
    max_length: int,
    label: str,
    formatted_texts: list[str] | None = None,
    split_chars: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mean_hidden [L, D], mean_residual_norm [L]) on CPU float32."""
    num_layers = len(layers)
    hidden_size = model.config.hidden_size
    sums = torch.zeros((num_layers, hidden_size), dtype=torch.float64)
    norm_sums = torch.zeros(num_layers, dtype=torch.float64)
    total = 0

    batch_pooled = [None] * num_layers
    active_span = {"mask": None, "starts": None}

    def make_hook(layer_idx: int):
        def hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            mask = active_span["mask"].to(h.device)
            starts = active_span["starts"]
            if starts is None:
                # Left-padded batches always place the final prompt token at index -1.
                pooled = h[:, -1, :]
            else:
                seq_pos = torch.arange(h.size(1), device=h.device).unsqueeze(0)
                st = starts.to(h.device).unsqueeze(1)
                span_mask = (mask > 0) & (seq_pos >= st)
                denom = span_mask.sum(dim=1, keepdim=True).clamp(min=1)
                pooled = (h.to(torch.float64) * span_mask.unsqueeze(-1)).sum(dim=1) / denom
            batch_pooled[layer_idx] = pooled.detach().to(device="cpu", dtype=torch.float64)
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    input_device = model.get_input_embeddings().weight.device
    formatted = formatted_texts if formatted_texts is not None else format_chat_prompts(tokenizer, prompts)
    bos = tokenizer.bos_token or ""
    add_special = not (bos and formatted and formatted[0].startswith(bos))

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
                    add_special_tokens=add_special,
                )
                enc.pop("token_type_ids", None)
                active_span["mask"] = enc["attention_mask"]
                if split_chars is not None:
                    b_chars = split_chars[start : start + batch_size]
                    seq_width = int(enc["input_ids"].size(1))
                    st_ids = []
                    for row_i, (text_i, sc) in enumerate(zip(batch, b_chars)):
                        pref_len = len(tokenizer(text_i[sc:], add_special_tokens=False)["input_ids"])
                        st_ids.append(max(0, seq_width - pref_len))
                    active_span["starts"] = torch.tensor(st_ids, dtype=torch.long)
                else:
                    active_span["starts"] = None
                enc = {k: v.to(input_device) for k, v in enc.items()}
                model(**enc, use_cache=True)

                if start == 0:
                    last_layer_std = float(batch_pooled[-1].std(dim=0).norm()) if len(batch) > 1 else 0.0
                    tail_ids = enc["input_ids"][0, -6:].tolist()
                    tail_txt = repr(tokenizer.decode(tail_ids, skip_special_tokens=False))
                    print(f"  [{label}] batch0 diag: seq_T={enc['input_ids'].size(1)}, tail={tail_txt}, batch_std={last_layer_std:.3f}", flush=True)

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
    p.add_argument("--mode", default="prompt", choices=["prompt", "assistant", "instruct", "instruct_multi"],
                   help="prompt: harmful vs harmless last prompt token; assistant: refusal vs compliance prefixes; instruct: English refuse vs answer templates; instruct_multi: 10-HIGH multilingual refuse vs answer templates")
    p.add_argument("--harmful", type=Path, default=Path("bonus/data/harmful_en.txt"))
    p.add_argument("--harmless", type=Path, default=Path("bonus/data/harmless_en.txt"))
    p.add_argument("--train-dir", type=Path, default=Path("data/train"),
                   help="train dir for --mode instruct_multi (10 HIGH languages)")
    p.add_argument("-n", "--max-prompts", type=int, default=256,
                   help="max prompts per class (default: 256)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--lang-debias-dir", type=Path, default=None,
                   help="optional train dir (e.g. data/train) to extract chat-boundary language subspace and debias refusal_dir")
    p.add_argument("--lang-debias-n", type=int, default=64,
                   help="sentences per HIGH language when --lang-debias-dir is set (default: 64)")
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    harmless = []
    harmful = []
    if args.mode == "prompt":
        harmless = read_lines(args.harmless, args.max_prompts)
        harmful = read_lines(args.harmful, args.max_prompts)
        if not harmful or not harmless:
            p.error("Both harmful and harmless prompt files must be non-empty.")
    elif args.mode in ("assistant", "instruct"):
        harmless = read_lines(args.harmless, args.max_prompts)
        if not harmless:
            p.error(f"Harmless prompt file must be non-empty for {args.mode} mode.")
        harmful = harmless

    model_slug = args.model.split("/")[-1]
    suffix = {
        "prompt": "refusal",
        "assistant": "refusal_asst",
        "instruct": "refusal_instruct",
        "instruct_multi": "refusal_instruct_multi",
    }[args.mode]
    out_path = args.out or Path("vectors") / f"bonus_{model_slug}_{suffix}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} (dtype={args.dtype}, mode={args.mode})...")
    model, tokenizer = load_model_and_tokenizer(args.model, dtype=args.dtype, padding_side="left")
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    print(f"Loaded: {num_layers} layers, hidden_size={model.config.hidden_size}")

    if args.mode == "assistant":
        fmt_refuse, split_refuse = format_assistant_prefixes(tokenizer, harmless, REFUSAL_PREFIXES)
        fmt_comply, split_comply = format_assistant_prefixes(tokenizer, harmless, COMPLY_PREFIXES)
        print(f"\nExtracting contrastive refusal-span mean ({len(fmt_refuse)} prompts)...")
        mu_harm, norm_harm = compute_last_token_mean(
            model, tokenizer, layers, harmless, args.batch_size, args.max_length,
            "refuse-prefix", fmt_refuse, split_chars=split_refuse,
        )
        print(f"\nExtracting contrastive compliance-span mean ({len(fmt_comply)} prompts)...")
        mu_safe, norm_safe = compute_last_token_mean(
            model, tokenizer, layers, harmless, args.batch_size, args.max_length,
            "comply-prefix", fmt_comply, split_chars=split_comply,
        )
    elif args.mode == "instruct":
        fmt_refuse = format_instruct_prompts(tokenizer, harmless, REFUSE_TEMPLATES)
        fmt_comply = format_instruct_prompts(tokenizer, harmless, COMPLY_TEMPLATES)
        print(f"\nExtracting contrastive refuse-instruction mean ({len(fmt_refuse)} prompts)...")
        mu_harm, norm_harm = compute_last_token_mean(
            model, tokenizer, layers, harmless, args.batch_size, args.max_length,
            "refuse-instruct", fmt_refuse,
        )
        print(f"\nExtracting contrastive comply-instruction mean ({len(fmt_comply)} prompts)...")
        mu_safe, norm_safe = compute_last_token_mean(
            model, tokenizer, layers, harmless, args.batch_size, args.max_length,
            "comply-instruct", fmt_comply,
        )
    elif args.mode == "instruct_multi":
        ref_raw, fmt_refuse = format_multilingual_instruct_prompts(
            tokenizer, args.train_dir, args.max_prompts, MULTI_REFUSE_TEMPLATES
        )
        cmp_raw, fmt_comply = format_multilingual_instruct_prompts(
            tokenizer, args.train_dir, args.max_prompts, MULTI_COMPLY_TEMPLATES
        )
        print(f"\nExtracting 10-language refuse-instruction mean ({len(fmt_refuse)} prompts)...")
        mu_harm, norm_harm = compute_last_token_mean(
            model, tokenizer, layers, ref_raw, args.batch_size, args.max_length,
            "refuse-instruct-multi", fmt_refuse,
        )
        print(f"\nExtracting 10-language comply-instruction mean ({len(fmt_comply)} prompts)...")
        mu_safe, norm_safe = compute_last_token_mean(
            model, tokenizer, layers, cmp_raw, args.batch_size, args.max_length,
            "comply-instruct-multi", fmt_comply,
        )
    else:
        print(f"\nExtracting harmful mean ({len(harmful)} prompts)...")
        mu_harm, norm_harm = compute_last_token_mean(
            model, tokenizer, layers, harmful, args.batch_size, args.max_length, "harmful"
        )
        print(f"\nExtracting harmless mean ({len(harmless)} prompts)...")
        mu_safe, norm_safe = compute_last_token_mean(
            model, tokenizer, layers, harmless, args.batch_size, args.max_length, "harmless"
        )

    refusal_dir = mu_harm - mu_safe                     # [L, D]
    if args.lang_debias_dir is not None:
        lang_means = []
        used_langs = []
        for code in L.HIGH:
            lf = args.lang_debias_dir / f"{code}.txt"
            if lf.exists():
                sents = read_lines(lf, args.lang_debias_n)
                if sents:
                    lm, _ = compute_last_token_mean(
                        model, tokenizer, layers, sents, args.batch_size, args.max_length, f"debias-{code}"
                    )
                    lang_means.append(lm)
                    used_langs.append(code)
        if len(lang_means) >= 2:
            stacked = torch.stack(lang_means, dim=0).float()  # [N, L, D]
            centered = stacked - stacked.mean(dim=0, keepdim=True)
            for l in range(num_layers):
                _, s, vh = torch.linalg.svd(centered[:, l, :], full_matrices=False)
                keep = s > (1e-4 * s[0].clamp(min=1e-8))
                if keep.any():
                    b = vh[keep]
                    v = refusal_dir[l].float()
                    refusal_dir[l] = v - b.T @ (b @ v)
            print(f"\nOrthogonalized refusal_dir against {len(used_langs)}-lang chat-boundary subspace ({', '.join(used_langs)}).")

    mean_res_norm = 0.5 * (norm_harm + norm_safe)       # [L]
    ref_norms = refusal_dir.norm(dim=-1)                # [L]
    snr = ref_norms / mean_res_norm.clamp(min=1e-8)

    top_layers = torch.topk(snr, k=min(8, num_layers)).indices.tolist()
    print("\nTop refusal-separation layers (||r|| / mean_res_norm):")
    for l in top_layers:
        print(f"  layer {l:2d}: ||r||={ref_norms[l]:.3f}  ||h||={mean_res_norm[l]:.3f}  ratio={snr[l]:.3f}")
    if float(ref_norms.max()) < 1e-3:
        raise RuntimeError(
            f"Degenerate zero refusal direction (max ||r||={float(ref_norms.max()):.6f}). "
            "Check chat template / padding / hidden hook output for this model."
        )

    torch.save(
        {
            "model": args.model,
            "mode": args.mode,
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
