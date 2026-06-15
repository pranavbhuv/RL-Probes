"""
Component 2.2: the Agent — trainable generator + frozen-reference reward, in one
base model via LoRA adapter toggling.

  generate(algo, n) : adapters ON  -> the generator proposes buggy tasks
  reward(code, algo): adapters OFF -> frozen reference feeds the probe

A FIXED generation prompt (no difficulty hint) is used so that, during training,
the ONLY thing that can change the output distribution is the LoRA weights.
"""
import joblib
import numpy as np
import torch
from peft import LoraConfig, get_peft_model

from src import config
from src.corpus.generator import extract_code, validate_and_clean
from src.corpus.reference_algos import REFERENCE
from src.labeling.label_tasks import fix_prompt
from src.llm import chat, load


def gen_prompt(code: str):
    return [
        {"role": "system", "content":
            "You introduce a single realistic bug into correct Python code to "
            "create a debugging exercise for students."},
        {"role": "user", "content":
            f"Here is a correct implementation:\n\n```python\n{code}\n```\n\n"
            f"Introduce exactly ONE small, realistic bug so it fails some test "
            f"cases. Keep the function name and signature identical. Return ONLY "
            f"the full modified code in a single ```python code block, with no "
            f"explanation."},
    ]


class Agent:
    def __init__(self, lora_r: int = 8, adapter_path: str | None = None):
        base, self.tok = load(config.SOLVER_MODEL)
        if adapter_path:                      # load a previously trained adapter
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(base, adapter_path)
        else:
            lcfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r,
                              target_modules=["q_proj", "v_proj"],
                              lora_dropout=0.0, task_type="CAUSAL_LM")
            self.model = get_peft_model(base, lcfg)
        self.probe = joblib.load(config.PROBES_DIR / "probe.joblib")

    def generate(self, algo: str, n: int, temperature: float = 1.0,
                 use_adapter: bool = True) -> list:
        """Generate n buggy variants. use_adapter=False toggles the adapter OFF
        to sample from the untrained base generator (for A/B comparison)."""
        import contextlib
        ctx = (contextlib.nullcontext() if use_adapter
               else self.model.disable_adapter())
        with ctx:
            outs = chat(self.model, self.tok, gen_prompt(REFERENCE[algo]["code"]),
                        do_sample=True, temperature=temperature, top_p=0.95,
                        max_new_tokens=400, num_return_sequences=n)
        return [extract_code(o) for o in outs]

    def _frozen_activation(self, buggy_code: str) -> np.ndarray:
        text = self.tok.apply_chat_template(fix_prompt(buggy_code),
                                            tokenize=False,
                                            add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad(), self.model.disable_adapter():   # frozen reference
            out = self.model(**inputs, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)[:, 0]
        vec = (hs[config.LAYER].mean(0) if config.POOLING == "mean"
               else hs[config.LAYER][-1])
        return vec.float().cpu().numpy()[None, :]

    def reward(self, buggy_code, algo: str) -> tuple[float, str | None]:
        """validity-gated probe reward. Returns (reward, clean_code_or_None)."""
        clean, _ = validate_and_clean(buggy_code, REFERENCE[algo])
        if clean is None:
            return 0.0, None
        score = float(self.probe.predict_proba(self._frozen_activation(clean))[0, 1])
        return score, clean


# --- Component 2.2 demo: measure the baseline before any training -----------
if __name__ == "__main__":
    import time

    def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    log("Building agent (base model + LoRA + probe)...")
    agent = Agent()

    n_per_algo = 4
    rewards, valid, total = [], 0, 0
    for algo in REFERENCE:
        for code in agent.generate(algo, n_per_algo):
            total += 1
            r, clean = agent.reward(code, algo)
            if clean is not None:
                valid += 1
                rewards.append(r)
            log(f"  {algo}: reward={r:.3f}{'' if clean else '  (invalid)'}")

    rewards = np.array(rewards)
    log("")
    log("=" * 60)
    log(f"BASELINE over {total} generations:")
    log(f"  valid (real bug) rate : {valid}/{total} = {valid/total:.0%}")
    if len(rewards):
        log(f"  mean probe reward     : {rewards.mean():.3f}")
        log(f"  probe-in-band rate    : {(rewards > 0.5).mean():.0%} "
            f"(reward > 0.5, among valid)")
    log("=" * 60)
