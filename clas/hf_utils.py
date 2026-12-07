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

