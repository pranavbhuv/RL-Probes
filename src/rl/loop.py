"""
Component 2.3: expert-iteration training loop.

Repeat: generate -> reward -> keep winners (reward > thresh) -> LoRA-SFT on the
winners -> re-measure. The generator shifts toward tasks the probe scores
in-band. We log the probe-in-band rate each iteration (the learning curve);
the honest true-rate check (real solver) is Component 2.4.
"""
import argparse
import random
import time

import numpy as np
import torch

from src import config
from src.corpus.reference_algos import REFERENCE
from src.rl.agent import Agent, gen_prompt


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_example(tok, correct_code, clean_buggy, device):
    """Tokenize a (prompt -> code block) SFT example; mask loss on the prompt."""
    msgs = gen_prompt(correct_code)
    prompt_text = tok.apply_chat_template(msgs, tokenize=False,
                                          add_generation_prompt=True)
    answer = f"```python\n{clean_buggy}\n```"
    full = msgs + [{"role": "assistant", "content": answer}]
    full_text = tok.apply_chat_template(full, tokenize=False)

    enc = tok(full_text, return_tensors="pt").to(device)
    plen = tok(prompt_text, return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[0, :plen] = -100               # learn only the code block
    return enc["input_ids"], enc["attention_mask"], labels


def train_on_winners(agent, winners, epochs, lr):
    trainable = [p for p in agent.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    agent.model.train()
    dev = agent.model.device
    losses = []
    for _ in range(epochs):
        random.shuffle(winners)
        for algo, clean in winners:
            ids, mask, labels = build_example(agent.tok, REFERENCE[algo]["code"],
                                              clean, dev)
            loss = agent.model(input_ids=ids, attention_mask=mask,
                               labels=labels).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
    agent.model.eval()
    return float(np.mean(losses)) if losses else float("nan")


def evaluate(agent, n_per_algo):
    agent.model.eval()
    rewards, valid, total = [], 0, 0
    for algo in REFERENCE:
        for code in agent.generate(algo, n_per_algo):
            total += 1
            r, clean = agent.reward(code, algo)
            if clean is not None:
                valid += 1
                rewards.append(r)
    rewards = np.array(rewards) if rewards else np.array([0.0])
    return {"in_band": float((rewards > 0.5).mean()),
            "mean_reward": float(rewards.mean()),
            "valid_rate": valid / total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--gens_per_algo", type=int, default=8)
    ap.add_argument("--eval_per_algo", type=int, default=4)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    log(f"Config: {vars(args)}")
    agent = Agent()

    base = evaluate(agent, args.eval_per_algo)
    log(f"[iter 0 / baseline] probe-in-band={base['in_band']:.0%} "
        f"mean_reward={base['mean_reward']:.3f} valid={base['valid_rate']:.0%}")

    for it in range(1, args.iters + 1):
        # 1-3: collect winners
        winners = []
        seen = 0
        for algo in REFERENCE:
            for code in agent.generate(algo, args.gens_per_algo):
                seen += 1
                r, clean = agent.reward(code, algo)
                if clean is not None and r > args.thresh:
                    winners.append((algo, clean))
        log(f"[iter {it}] collected {len(winners)} winners from {seen} gens")
        if not winners:
            log("  no winners this round; skipping update."); continue
        # 4: train
        avg_loss = train_on_winners(agent, winners, args.epochs, args.lr)
        # 5: re-measure
        m = evaluate(agent, args.eval_per_algo)
        log(f"[iter {it}] train_loss={avg_loss:.3f} | "
            f"probe-in-band={m['in_band']:.0%} "
            f"mean_reward={m['mean_reward']:.3f} valid={m['valid_rate']:.0%}")

    out = config.PROBES_DIR.parent / "rl_adapter"
    agent.model.save_pretrained(str(out))
    log(f"Saved LoRA adapter -> {out}")


if __name__ == "__main__":
    main()
