"""Shared model loading + a thin chat helper. Used by the generator, the
solver/labeler, and (with output_hidden_states) the activation extractor."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import config


def load(model_id: str | None = None, output_hidden_states: bool = False):
    model_id = model_id or config.SOLVER_MODEL
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        output_hidden_states=output_hidden_states,
    ).to(config.device()).eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok


def chat(model, tok, messages, **gen_kwargs) -> list[str]:
    """Apply the chat template, generate, return decoded completion(s).
    Returns a list (length = num_return_sequences, default 1)."""
    text = tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    plen = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, pad_token_id=tok.pad_token_id, **gen_kwargs)
    return [tok.decode(out[i][plen:], skip_special_tokens=True)
            for i in range(out.shape[0])]
