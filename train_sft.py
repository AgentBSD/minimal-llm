"""
train_sft.py — Stage 2: Supervised Fine-Tuning (How a Base LLM Becomes ChatGPT / Claude).

WHY PRETRAINING IS NOT ENOUGH:
    A pretrained model is just a document autocomplete engine. If you type
    "What is 14 + 27?", a base model might reply "What is 15 + 28? What is 16 + 29?"
    because that looks like a worksheet!

HOW SFT FIXES THIS (TWO SIMPLE IDEAS):
    1. Chat Template: wrap every conversation in special role tokens:
           <|user|> Compute 14 + 27 <|end|><|assistant|> <think> 14+27=41 </think> Answer: 41 <|end|>
    2. Loss Masking (ignore_index = -100):
           We feed the whole sequence into the Transformer so the model READS
           the user prompt, but we set targets = -100 on all user tokens.
           The model is ONLY penalized on predicting the assistant's reply and <|end|>!

    That's literally 90% of what turns a base GPT into an instruction-following chatbot.
    We train on a mix of:
      - Verifiable step-by-step arithmetic reasoning (so Stage 3 GRPO RL can
        improve it further with a Python verifier!)
      - General AI/chat Q&A pairs (or your own `--jsonl` dataset on Colab!)

USAGE:
    uv run python train_sft.py --init checkpoints/pretrained.pt
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from model import GPT, GPTConfig, make_optimizer
from tokenizer import BPETokenizer

# Small built-in chat examples so the model also answers basic questions about itself
CHAT_QA_PAIRS = [
    ("Who are you?", "I am a minimal Transformer LLM trained from scratch in PyTorch."),
    ("What is attention?", "Attention compares every token's Query against past Keys via dot products, applies softmax, and mixes their Values."),
    ("Why do we use a causal mask?", "A causal mask blocks future tokens with -inf before softmax so the model cannot cheat during training."),
    ("What is SFT?", "Supervised Fine-Tuning trains a base model on user/assistant dialogues while masking loss on user tokens."),
    ("What is GRPO?", "GRPO samples multiple answers per prompt, scores them with a verifier, and reinforces above-average rollouts."),
    ("What is a KV cache?", "A KV cache stores past Key and Value tensors during generation so we do not recompute them every token."),
    ("What does RMSNorm do?", "RMSNorm rescales each token vector by its root mean square to keep activations and gradients stable."),
    ("Hello!", "Hello! Ask me a question or give me an addition problem like: Compute 14 + 23"),
]


def format_math_example(a: int, b: int) -> tuple[str, str]:
    """
    Create a step-by-step chain-of-thought addition example.
    Decomposing into ones + tens makes it learnable by a tiny transformer AND
    gives a crisp format that Stage 3 GRPO can verify and reinforce!
    """
    a_tens, a_ones = divmod(a, 10)
    b_tens, b_ones = divmod(b, 10)
    ones_sum = a_ones + b_ones
    tens_sum = (a_tens + b_tens) * 10
    total = a + b
    user = f"Compute {a} + {b}"
    assistant = f"<think> {a_ones}+{b_ones}={ones_sum}, {a_tens*10}+{b_tens*10}={tens_sum}, {tens_sum}+{ones_sum}={total} </think> Answer: {total}"
    return user, assistant


def build_sft_dataset(seed: int = 42, max_num: int = 29) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Build deterministic train / held-out-val splits of addition problems + chat Q&A.
    Holding out 20% of (a, b) pairs guarantees we test genuine generalization, not memorization!
    """
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(1, max_num + 1) for b in range(1, max_num + 1)]
    rng.shuffle(pairs)

    n_val = max(60, int(0.15 * len(pairs)))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    train_examples = [format_math_example(a, b) for a, b in train_pairs]
    # Mix in chat Q&A pairs (repeated slightly so the model learns them alongside math)
    for _ in range(8):
        train_examples.extend(CHAT_QA_PAIRS)
    rng.shuffle(train_examples)

    val_examples = [format_math_example(a, b) for a, b in val_pairs]
    return train_examples, val_examples


def load_jsonl_dataset(path: Path) -> list[tuple[str, str]]:
    """Optional: load custom {"user": "...", "assistant": "..."} pairs from a JSONL file."""
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append((row["user"], row["assistant"]))
    return examples


def encode_sft_example(
    tokenizer: BPETokenizer,
    user_text: str,
    assistant_text: str,
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """
    Encode one (user, assistant) pair into `(input_ids, target_ids)` with LOSS MASKING.

    Example layout:
        tokens:  [<|user|>,  " Compute", " 5+3", <|end|>, <|assistant|>, " <think>...", " 8", <|end|>]
        x:       tokens[:-1]
        y:       [  -100,       -100,     -100,    -100,   " <think>...", ...,         <|end|>]
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                   MASKED (ignored by cross_entropy)       TRAINED (model learns to predict these!)
    """
    prompt_str = f"<|user|> {user_text} <|end|><|assistant|> "
    reply_str = f"{assistant_text} <|end|>"

    prompt_ids = tokenizer.encode(prompt_str, allow_special=True)
    reply_ids = tokenizer.encode(reply_str, allow_special=True)

    full_ids = (prompt_ids + reply_ids)[: max_seq_len + 1]
    x = full_ids[:-1]
    y = full_ids[1:]

    # Mask every target position that belongs to the prompt (everything before the first reply token).
    # Note: y[k] predicts full_ids[k + 1], so the first reply token is at y[len(prompt_ids) - 1].
    mask_until = max(0, len(prompt_ids) - 1)
    y = [(-100 if i < mask_until else tid) for i, tid in enumerate(y)]
    return x, y


def make_padded_batch(
    encoded_examples: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = random.choices(encoded_examples, k=batch_size)
    max_len = max(len(x) for x, _ in batch)

    x_batch = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    y_batch = torch.full((batch_size, max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        x_batch[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        y_batch[i, : len(y)] = torch.tensor(y, dtype=torch.long)

    return x_batch.to(device), y_batch.to(device)


@torch.no_grad()
def evaluate_math_accuracy(
    model: GPT,
    tokenizer: BPETokenizer,
    val_examples: list[tuple[str, str]],
    device: torch.device,
    n_eval: int = 30,
) -> float:
    """Measure exact greedy answer accuracy on held-out addition problems."""
    model.eval()
    correct = 0
    end_id = tokenizer.special_id("<|end|>")

    for user_text, gold_reply in val_examples[:n_eval]:
        gold_ans = gold_reply.split("Answer:")[-1].strip()
        prompt = f"<|user|> {user_text} <|end|><|assistant|> "
        idx = torch.tensor([tokenizer.encode(prompt, allow_special=True)], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=80, temperature=0.0, stop_token_id=end_id)
        completion = tokenizer.decode(out[0, idx.size(1) :].tolist(), skip_special=True)
        pred_ans = completion.split("Answer:")[-1].strip().split()[0] if "Answer:" in completion else ""
        if pred_ans == gold_ans:
            correct += 1

    model.train()
    return correct / max(1, min(n_eval, len(val_examples)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Chat + Reasoning Supervised Fine-Tuning (SFT).")
    parser.add_argument("--init", type=str, default="checkpoints/pretrained.pt", help="Pretrained checkpoint to start from")
    parser.add_argument("--jsonl", type=str, default=None, help="Optional custom JSONL chat dataset")
    parser.add_argument("--steps", type=int, default=450, help="SFT gradient steps")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--out", type=str, default="checkpoints/sft.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load pretrained model + tokenizer
    init_path = Path(args.init)
    if not init_path.exists():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found at {init_path}. Run `uv run python train_pretrain.py` first!"
        )
    ckpt = torch.load(init_path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    tokenizer = BPETokenizer.load(ckpt["tokenizer_path"])

    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[SFT] Loaded pretrained model ({model.count_parameters():,} params) from {init_path} on {device}")

    # 2. Prepare SFT dataset
    if args.jsonl:
        all_ex = load_jsonl_dataset(Path(args.jsonl))
        split = max(1, int(0.9 * len(all_ex)))
        train_ex, val_ex = all_ex[:split], all_ex[split:]
    else:
        train_ex, val_ex = build_sft_dataset(seed=args.seed)

    train_encoded = [encode_sft_example(tokenizer, u, a, cfg.max_seq_len) for u, a in train_ex]
    val_encoded = [encode_sft_example(tokenizer, u, a, cfg.max_seq_len) for u, a in val_ex]
    print(f"[SFT] Dataset: {len(train_encoded)} train examples, {len(val_encoded)} held-out val examples")

    # Show ONE concrete example of loss masking so you can see exactly how SFT works
    ex_x, ex_y = train_encoded[0]
    masked_count = sum(1 for t in ex_y if t == -100)
    trained_count = len(ex_y) - masked_count
    print(f"[SFT] Loss-masking anatomy on example 0: {masked_count} user tokens MASKED (-100), {trained_count} assistant tokens TRAINED")
    print(f"      User      : {train_ex[0][0]}")
    print(f"      Assistant : {train_ex[0][1]}\n")

    # 3. Fine-tuning loop (same backprop engine as pretraining, just masked loss!)
    optimizer = make_optimizer(model, lr=args.lr, weight_decay=0.01)
    pad_id = tokenizer.special_id("<|eos|>")
    t0 = time.time()

    for step in range(args.steps + 1):
        if step % 90 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = make_padded_batch(val_encoded, min(32, len(val_encoded)), pad_id, device)
                _, vloss, _ = model(vx, vy)
            acc = 0.0 if args.jsonl else evaluate_math_accuracy(model, tokenizer, val_ex, device, n_eval=25)
            print(
                f"step {step:4d}/{args.steps} | val sft loss {vloss.item():.3f} | "
                f"held-out math acc {acc*100:5.1f}% | elapsed {time.time() - t0:.1f}s"
            )
            model.train()
            if step == args.steps:
                break

        x, y = make_padded_batch(train_encoded, args.batch_size, pad_id, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # 4. Save SFT checkpoint (ready for chat OR Stage 3 GRPO RL!)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(cfg),
            "tokenizer_path": ckpt["tokenizer_path"],
            "stage": "sft",
        },
        out_path,
    )
    print(f"\n[SFT] Saved chat/reasoning model -> {out_path}")

    # Quick demo replies
    end_id = tokenizer.special_id("<|end|>")
    for demo_q in ["What is attention?", val_ex[0][0], val_ex[1][0]]:
        prompt = f"<|user|> {demo_q} <|end|><|assistant|> "
        idx = torch.tensor([tokenizer.encode(prompt, allow_special=True)], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=80, temperature=0.0, stop_token_id=end_id)
        reply = tokenizer.decode(out[0, idx.size(1) :].tolist(), skip_special=True)
        print(f"  Q: {demo_q}\n  A: {reply}")


if __name__ == "__main__":
    main()
