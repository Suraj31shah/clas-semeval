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


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "auto",
    padding_side: str = "left",
    load_in_4bit: bool = False,
):
    """Load an AutoModelForCausalLM and AutoTokenizer with device_map='auto' (optional 4-bit NF4)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = resolve_torch_dtype(dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side

    kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        kwargs["torch_dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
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
) -> list[str]:
    """Deterministic batched generation using left-padded inputs."""
    import time

    input_device = model.get_input_embeddings().weight.device
    outputs = []
    total_batches = (len(prompts) + batch_size - 1) // batch_size if prompts else 0
    t0 = time.monotonic()
    with torch.inference_mode():
        for batch_idx, start in enumerate(range(0, len(prompts), batch_size), 1):
            batch = prompts[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True)
            enc.pop("token_type_ids", None)
            enc = enc.to(input_device)
            prompt_len = enc["input_ids"].size(1)
            gen = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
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


