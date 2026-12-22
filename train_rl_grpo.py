"""
train_rl_grpo.py — Stage 3: RL with Verifiable Rewards (GRPO, DeepSeek-R1 style).

WHY THIS IS THE FRONTIER OF AI (AND RSI):
    In Pretraining and SFT, the model only imitates human-written text.
    In RLVR (Reinforcement Learning with Verifiable Rewards), the model
    generates its OWN attempts, a Python verifier checks if the answer is right,
    and the model updates its weights to do MORE of what worked and LESS of
    what failed. No human labels required — this is the engine behind o1/o3,
    DeepSeek-R1, and early self-improving systems.

HOW GRPO (Group Relative Policy Optimization) WORKS IN 5 STEPS:
    1. Take a problem prompt (e.g. "Compute 18 + 27")
    2. Rollout: sample G candidate answers from the model (temperature > 0)
    3. Verify:  score each candidate with a pure Python verifier -> rewards r_1..r_G
    4. Group-Relative Advantage:
           A_i = (r_i - mean(r)) / (std(r) + 1e-6)
       (Answers better than the group average get positive advantage; worse get negative!)
    5. Policy Update + KL Penalty:
           Push UP the log-probability of tokens in positive-advantage rollouts,
           push DOWN tokens in negative-advantage rollouts,
           and add a KL penalty against the frozen SFT reference model so the
           model doesn't drift into reward-hacking gibberish!

USAGE:
    uv run python train_rl_grpo.py --init checkpoints/sft.pt
"""

from __future__ import annotations

import argparse
import copy
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig, make_optimizer
from tokenizer import BPETokenizer

ANSWER_REGEX = re.compile(r"Answer:\s*(-?\d+)")


def verify_reward(completion: str, expected_answer: int) -> float:
    """
    Pure Python verifiable reward function (zero human labelers, zero neural reward model).
      +0.15 if it uses the <think> ... </think> Answer: N structure
      +1.00 if the extracted integer matches the true sum!
    """
    reward = 0.0
    if "<think>" in completion and "</think>" in completion and "Answer:" in completion:
        reward += 0.15

    match = ANSWER_REGEX.search(completion)
    if match is not None:
        try:
            pred = int(match.group(1))
            if pred == expected_answer:
                reward += 1.0
        except ValueError:
            pass
    return reward


@torch.no_grad()
def sample_group_rollouts(
    model: GPT,
    prompt_ids: list[int],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    end_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate `group_size` independent rollouts in parallel for ONE prompt.

    Returns:
        full_ids:        (G, T_total) prompt + generated completion tokens
        completion_mask: (G, T_total - 1) 1.0 on generated tokens up to first <|end|>, else 0.0
    """
    model.eval()
    G = group_size
    prompt_len = len(prompt_ids)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device).repeat(G, 1)
    finished = torch.zeros(G, dtype=torch.bool, device=device)

    past_kvs = None
    for _ in range(max_new_tokens):
        if idx.size(1) >= model.config.max_seq_len:
            break
        idx_cond = idx if past_kvs is None else idx[:, -1:]
        logits, _, past_kvs = model(idx_cond, past_kvs=past_kvs)
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)  # (G, 1)

        # Keep padding finished sequences with end_token_id
        next_id = torch.where(finished.unsqueeze(1), torch.full_like(next_id, end_token_id), next_id)
        idx = torch.cat([idx, next_id], dim=1)
        finished = finished | (next_id.squeeze(1) == end_token_id)
        if finished.all():
            break

    # Build mask aligned with targets `full_ids[:, 1:]`:
    # Position k predicts token `full_ids[:, k + 1]`.
    # First generated token is at index `prompt_len` -> target index `prompt_len - 1`.
    T_targets = idx.size(1) - 1
    mask = torch.zeros((G, T_targets), dtype=torch.float32, device=device)
    for g in range(G):
        for t in range(prompt_len - 1, T_targets):
            mask[g, t] = 1.0
            if idx[g, t + 1].item() == end_token_id:
                break  # Include <|end|> itself, mask everything after it

    return idx, mask


def sequence_token_logprobs(model: GPT, full_ids: torch.Tensor) -> torch.Tensor:
    """
    Compute log P(token_{t+1} | token_{<=t}) for every position in `full_ids`.
    Returns tensor of shape (G, T - 1).
    """
    inputs = full_ids[:, :-1]
    targets = full_ids[:, 1:]
    logits, _, _ = model(inputs)                       # (G, T-1, V)
    log_probs = F.log_softmax(logits, dim=-1)          # (G, T-1, V)
    # Gather the log-prob of the actual token that was generated at each position
    token_logp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return token_logp


@torch.no_grad()
def evaluate_accuracy(
    model: GPT,
    tokenizer: BPETokenizer,
    problems: list[tuple[int, int]],
    device: torch.device,
) -> float:
    model.eval()
    end_id = tokenizer.special_id("<|end|>")
    correct = 0
    for a, b in problems:
        prompt = f"<|user|> Compute {a} + {b} <|end|><|assistant|> "
        idx = torch.tensor([tokenizer.encode(prompt, allow_special=True)], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=80, temperature=0.0, stop_token_id=end_id)
        completion = tokenizer.decode(out[0, idx.size(1) :].tolist(), skip_special=True)
        match = ANSWER_REGEX.search(completion)
        if match and int(match.group(1)) == (a + b):
            correct += 1
    model.train()
    return correct / max(1, len(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: GRPO RL with Verifiable Rewards (DeepSeek-R1 style).")
    parser.add_argument("--init", type=str, default="checkpoints/sft.pt")
    parser.add_argument("--steps", type=int, default=40, help="Number of GRPO policy update steps")
    parser.add_argument("--prompts-per-step", type=int, default=4, help="Prompts averaged per optimizer step")
    parser.add_argument("--group-size", type=int, default=8, help="Rollouts sampled per problem (G)")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.05, help="KL penalty weight against frozen SFT model")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="PPO/GRPO ratio clipping epsilon")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature for exploration")
    parser.add_argument("--out", type=str, default="checkpoints/rl_grpo.pt")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load SFT policy + keep a frozen reference copy for the KL penalty
    init_path = Path(args.init)
    if not init_path.exists():
        raise FileNotFoundError(
            f"SFT checkpoint not found at {init_path}. Run `uv run python train_sft.py` first!"
        )
    ckpt = torch.load(init_path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    tokenizer = BPETokenizer.load(ckpt["tokenizer_path"])
    end_id = tokenizer.special_id("<|end|>")

    policy = GPT(cfg).to(device)
    policy.load_state_dict(ckpt["model_state"])

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = make_optimizer(policy, lr=args.lr, weight_decay=0.0)

    # 2. Build verifiable math problems (held-out test set + online RL problem generator)
    rng = random.Random(args.seed)
    eval_problems = [(rng.randint(1, 29), rng.randint(1, 29)) for _ in range(40)]
    eval_set = set(eval_problems)

    acc_before = evaluate_accuracy(policy, tokenizer, eval_problems, device)
    print(f"[GRPO] Loaded SFT policy from {init_path} on {device}")
    print(f"[GRPO] Baseline greedy accuracy BEFORE RL: {acc_before*100:.1f}% (on {len(eval_problems)} held-out sums)\n")

    # 3. GRPO RL loop (accumulate gradients across `prompts_per_step` problems to cut variance)
    t0 = time.time()
    running_rewards: list[float] = []
    skipped_zero_var = 0
    total_prompts = 0

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        valid_groups = 0
        last_log_info = None
        step_kls: list[float] = []

        for _ in range(args.prompts_per_step):
            # Sample a problem NOT in the held-out eval set
            while True:
                a, b = rng.randint(1, 29), rng.randint(1, 29)
                if (a, b) not in eval_set:
                    break
            expected = a + b
            total_prompts += 1
            prompt_str = f"<|user|> Compute {a} + {b} <|end|><|assistant|> "
            prompt_ids = tokenizer.encode(prompt_str, allow_special=True)

            # (A) Rollout G candidate completions from current policy
            full_ids, comp_mask = sample_group_rollouts(
                policy,
                prompt_ids,
                group_size=args.group_size,
                max_new_tokens=80,
                temperature=args.temperature,
                end_token_id=end_id,
                device=device,
            )

            # (B) Grade each rollout with our exact Python verifier
            rewards = []
            decoded_rollouts = []
            for g in range(args.group_size):
                gen_ids = full_ids[g, len(prompt_ids) :].tolist()
                if end_id in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(end_id)]
                text = tokenizer.decode(gen_ids, skip_special=True)
                decoded_rollouts.append(text)
                rewards.append(verify_reward(text, expected))

            r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
            running_rewards.append(r_tensor.mean().item())

            # (C) Group-relative advantage: A_i = (r_i - mean) / (std + eps)
            if r_tensor.std() < 1e-6:
                skipped_zero_var += 1
                continue

            advantages = (r_tensor - r_tensor.mean()) / (r_tensor.std() + 1e-6)  # (G,)

            with torch.no_grad():
                old_logp = sequence_token_logprobs(policy.eval(), full_ids)   # (G, T-1)
                ref_logp = sequence_token_logprobs(ref_model, full_ids)       # (G, T-1)

            # (D) GRPO clipped policy-gradient + KL penalty
            policy.train()
            cur_logp = sequence_token_logprobs(policy, full_ids)              # (G, T-1)
            ratio = torch.exp(cur_logp - old_logp)                            # pi_theta / pi_old

            adv_exp = advantages.unsqueeze(1)                                 # (G, 1)
            unclipped = ratio * adv_exp
            clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_exp
            pg_loss = -torch.min(unclipped, clipped)

            # Non-negative Schulman KL approximation: KL(policy || ref)
            log_ratio_ref = ref_logp - cur_logp
            kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

            per_token_loss = (pg_loss + args.kl_beta * kl) * comp_mask
            loss = per_token_loss.sum() / comp_mask.sum().clamp_min(1.0)
            (loss / args.prompts_per_step).backward()

            valid_groups += 1
            step_kls.append(((kl * comp_mask).sum() / comp_mask.sum().clamp_min(1.0)).item())
            last_log_info = (a, b, expected, rewards, decoded_rollouts)

        if valid_groups > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

        if (step % 10 == 0 or step == args.steps) and last_log_info is not None:
            a, b, expected, rewards, decoded_rollouts = last_log_info
            avg_r = sum(running_rewards[-20:]) / max(1, len(running_rewards[-20:]))
            avg_kl = sum(step_kls) / max(1, len(step_kls))
            best_idx = int(torch.argmax(torch.tensor(rewards)).item())
            worst_idx = int(torch.argmin(torch.tensor(rewards)).item())
            print(
                f"step {step:3d}/{args.steps} | avg reward {avg_r:.2f} | "
                f"kl {avg_kl:.4f} | elapsed {time.time() - t0:.1f}s"
            )
            print(f"  problem {a}+{b}={expected} | best  (r={rewards[best_idx]:.2f}): {decoded_rollouts[best_idx][:85]}")
            print(f"  problem {a}+{b}={expected} | worst (r={rewards[worst_idx]:.2f}): {decoded_rollouts[worst_idx][:85]}")

    acc_after = evaluate_accuracy(policy, tokenizer, eval_problems, device)
    print(
        f"\n[GRPO] Done! Greedy accuracy: {acc_before*100:.1f}% -> {acc_after*100:.1f}% "
        f"(zero-variance groups skipped: {skipped_zero_var}/{total_prompts})"
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": policy.state_dict(),
            "config": asdict(cfg),
            "tokenizer_path": ckpt["tokenizer_path"],
            "stage": "rl_grpo",
        },
        out_path,
    )
    print(f"[GRPO] Saved RL-trained model -> {out_path}")


if __name__ == "__main__":
    main()
