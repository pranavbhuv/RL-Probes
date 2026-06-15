import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {device}")

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, output_hidden_states=True
).to(device).eval()

msgs = [{"role": "user", "content": "What is 17 + 25?"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(text, return_tensors="pt").to(device)

with torch.no_grad():
    out = model(**inputs)

hs = out.hidden_states            # tuple: len = num_layers + 1
print(f"Hidden-state layers: {len(hs)}")             # expect 29 (28 + embeddings)
print(f"Shape of one layer:  {tuple(hs[0].shape)}")  # expect (1, seq_len, 1536)

mid = hs[14][0, -1, :]            # middle layer, last token = our "screenshot"
print(f'"Screenshot" vector: {tuple(mid.shape)}')    # expect (1536,)

# Sanity: also let it actually answer, to confirm generation works end-to-end
with torch.no_grad():
    gen = model.generate(**inputs, max_new_tokens=20, do_sample=False)
answer = tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(f"Sample answer: {answer!r}")
