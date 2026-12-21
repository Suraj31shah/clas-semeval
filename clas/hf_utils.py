"""Shared Hugging Face model loading and layer-discovery helpers."""

import torch

from clas.io_utils import resolve_vllm_dtype


def resolve_torch_dtype(dtype: str) -> torch.dtype:
    """Resolve 'auto' or a dtype name string into a torch.dtype."""
    resolved = resolve_vllm_dtype(dtype)
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[resolved]


def get_decoder_layers(model):
    """Return the ModuleList of transformer decoder blocks for common CausalLM architectures."""
    for path in (
        ("model", "layers"),       # Llama, Qwen, Cohere / Aya, Mistral, Gemma
        ("transformer", "h"),      # GPT-2 / GPT-J / Qwen1
        ("gpt_neox", "layers"),    # GPT-NeoX / Pythia
    ):
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise AttributeError(
        f"Could not locate decoder layers on {type(model).__name__}. "
        "Expected one of model.layers, transformer.h, or gpt_neox.layers."
    )


def load_model_and_tokenizer(model_name: str, dtype: str = "auto", padding_side: str = "left"):
    """Load an AutoModelForCausalLM and AutoTokenizer with device_map='auto'."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = resolve_torch_dtype(dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def format_chat_prompts(tokenizer, texts: list) -> list:
    """Wrap raw user texts with the model's chat template and generation prompt."""
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": t}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in texts
    ]


def generate_batched(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    max_tokens: int,
    log_every: int = 0,
    label: str = "generate",
    logits_processor=None,
) -> list[str]:
    """Deterministic batched generation using left-padded inputs."""
    import time

    input_device = model.get_input_embeddings().weight.device
    outputs = []
    total_batches = (len(prompts) + batch_size - 1) // batch_size if prompts else 0
    t0 = time.monotonic()
    gen_kwargs = {
        "max_new_tokens": max_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if logits_processor is not None:
        gen_kwargs["logits_processor"] = logits_processor
    with torch.inference_mode():
        for batch_idx, start in enumerate(range(0, len(prompts), batch_size), 1):
            batch = prompts[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True)
            enc.pop("token_type_ids", None)
            enc = enc.to(input_device)
            prompt_len = enc["input_ids"].size(1)
            if logits_processor is not None:
                for lp in logits_processor:
                    if hasattr(lp, "reset"):
                        lp.reset(prompt_len)
            gen = model.generate(**enc, **gen_kwargs)
            for seq in gen[:, prompt_len:]:
                outputs.append(tokenizer.decode(seq, skip_special_tokens=True).strip())
            if log_every and (batch_idx == 1 or batch_idx % log_every == 0 or batch_idx == total_batches):
                elapsed = time.monotonic() - t0
                eta = elapsed * (total_batches - batch_idx) / batch_idx
                print(
                    f"  [{label}] batch {batch_idx}/{total_batches} "
                    f"({len(outputs)}/{len(prompts)} prompts) | "
                    f"elapsed {elapsed/60:.1f}m | eta {eta/60:.1f}m",
                    flush=True,
                )
    return outputs


