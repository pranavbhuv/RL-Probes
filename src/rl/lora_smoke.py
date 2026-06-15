"""
De-risk the two RL primitives BEFORE building the training loop:
  1. LoRA forward+backward+optimizer step runs on MPS (finite loss, param moves)
  2. the adapter-toggle trick: disable_adapter() recovers the frozen base, so one
     base model serves as BOTH the trainable generator (adapters on) and the
     frozen reference for the reward (adapters off).
"""
import torch
from peft import LoraConfig, get_peft_model

from src import config
from src.llm import load


def main():
    model, tok = load(config.SOLVER_MODEL)
    lcfg = LoraConfig(r=8, lora_alpha=16,
                      target_modules=["q_proj", "v_proj"],
                      lora_dropout=0.0, task_type="CAUSAL_LM")
    pmodel = get_peft_model(model, lcfg)
    pmodel.print_trainable_parameters()

    enc = tok("def f():\n    return 1\n", return_tensors="pt").to(model.device)
    enc["labels"] = enc["input_ids"].clone()

    trainable = [p for p in pmodel.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-4)
    # NOTE: LoRA inits B=0, so on step 1 the A params have zero gradient and
    # don't move; only B moves. So check whether ANY trainable param moved.
    before = [p.detach().clone() for p in trainable]

    pmodel.train()
    out = pmodel(**enc)
    out.loss.backward()
    opt.step()

    moved = any(not torch.allclose(b, p.detach())
                for b, p in zip(before, trainable))
    print(f"loss={float(out.loss):.4f} finite={torch.isfinite(out.loss).item()} "
          f"| lora param moved={moved}")

    # after a step the adapter is non-zero, so toggling must change logits
    pmodel.eval()
    with torch.no_grad():
        on = pmodel(**{k: enc[k] for k in ("input_ids", "attention_mask")}).logits
        with pmodel.disable_adapter():
            off = pmodel(**{k: enc[k] for k in ("input_ids", "attention_mask")}).logits
    print(f"adapter on-vs-off logits differ={not torch.allclose(on, off)} "
          f"(frozen-reference toggle works)")
    print("\nBoth primitives OK." if (moved and not torch.allclose(on, off))
          else "\nPROBLEM: a primitive failed.")


if __name__ == "__main__":
    main()
