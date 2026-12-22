"""
train_pretrain.py — Stage 1: LLM Pretraining (Next-Token Prediction).

WHAT HAPPENS HERE:
    This is how GPT / Claude / Gemini start life: as a pure next-token predictor
    trained on raw text. Given tokens [t_0, t_1, ..., t_{T-1}], the model
    predicts [t_1, t_2, ..., t_T] at every position simultaneously.

    THE ENTIRE TRAINING LOOP IN 6 LINES:
        1. Grab a random batch of sequences (x, y) where y = x shifted by 1
        2. Forward pass:  logits, loss, _ = model(x, targets=y)
        3. Clear old grads: optimizer.zero_grad(set_to_none=True)
        4. Backprop:      loss.backward()        (computes gradient for every weight)
        5. Clip grads:    clip_grad_norm_(...)   (prevents exploding updates)
        6. Step weights:  optimizer.step()       (walks downhill on the loss surface)

USAGE:
    Local CPU (fast ~1-2 min run):
        uv run python train_pretrain.py --preset cpu

    Google Colab / Rented GPU (larger, smarter model):
        python train_pretrain.py --preset colab --data data/shakespeare.txt
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig, make_optimizer
from tokenizer import BPETokenizer

PRESETS = {
    # Fast enough to train and experiment on a Ryzen 5 CPU in ~1-2 minutes
    "cpu": dict(
        vocab_size=512,
        max_seq_len=128,
        n_layer=4,
        n_head=4,
        n_kv_head=2,     # GQA: 4 Q heads sharing 2 KV heads
        n_embd=128,
        dropout=0.05,
        batch_size=16,
        grad_accum=1,
        steps=600,
        lr=1.5e-3,
        min_lr=1.5e-4,
        warmup_steps=40,
        eval_interval=100,
        use_flash=False,
    ),
    # Sized for a Google Colab T4 / L4 / A100 or rented RTX 3090/4090 (~10M params)
    "colab": dict(
        vocab_size=2048,
        max_seq_len=256,
        n_layer=6,
        n_head=6,
        n_kv_head=2,     # GQA: 6 Q heads sharing 2 KV heads
        n_embd=384,
        dropout=0.1,
        batch_size=32,
        grad_accum=2,    # Effective batch = 64 sequences = 16,384 tokens/step
        steps=2500,
        lr=6e-4,
        min_lr=6e-5,
        warmup_steps=150,
        eval_interval=250,
        use_flash=True,
    ),
}


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup -> Cosine decay schedule (standard across all frontier LLMs)."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def get_batch(data: np.ndarray, batch_size: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random contiguous chunks of length `seq_len` from a 1D token array."""
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_data: np.ndarray,
    val_data: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_batches: int = 16,
) -> dict[str, float]:
    model.eval()
    out = {}
    for split, arr in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(eval_batches):
            x, y = get_batch(arr, batch_size, seq_len, device)
            _, loss, _ = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Pretrain a modern GPT LLM from scratch.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None)
    parser.add_argument("--data", type=str, default="data/shakespeare.txt")
    parser.add_argument("--steps", type=int, default=None, help="Override number of training steps")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override BPE vocab size")
    parser.add_argument("--out", type=str, default="checkpoints/pretrained.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preset_name = args.preset or ("colab" if device.type == "cuda" else "cpu")
    hp = dict(PRESETS[preset_name])
    if args.steps is not None:
        hp["steps"] = args.steps
    if args.vocab_size is not None:
        hp["vocab_size"] = args.vocab_size

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1. Load raw text corpus
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    text = data_path.read_text(encoding="utf-8")
    print(f"[Pretrain] Device: {device} | Preset: {preset_name} | Corpus: {data_path} ({len(text):,} chars)")

    # 2. Train (or reuse) Byte-Pair Encoding tokenizer
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok_path = out_path.parent / "tokenizer.json"

    t0 = time.time()
    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size=hp["vocab_size"])
    tokenizer.save(tok_path)
    print(f"[Pretrain] Trained BPE tokenizer (vocab={tokenizer.vocab_size}) in {time.time() - t0:.1f}s -> {tok_path}")

    # 3. Tokenize corpus and split 90% train / 10% validation
    t0 = time.time()
    token_ids = np.array(tokenizer.encode(text, allow_special=False), dtype=np.int32)
    split_idx = int(0.9 * len(token_ids))
    train_data = token_ids[:split_idx]
    val_data = token_ids[split_idx:]
    print(
        f"[Pretrain] Encoded {len(token_ids):,} tokens "
        f"(compression={len(text)/len(token_ids):.2f} chars/tok) in {time.time() - t0:.1f}s | "
        f"train={len(train_data):,}, val={len(val_data):,}"
    )

    # 4. Initialize the Transformer model
    cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=hp["max_seq_len"],
        n_layer=hp["n_layer"],
        n_head=hp["n_head"],
        n_kv_head=hp["n_kv_head"],
        n_embd=hp["n_embd"],
        dropout=hp["dropout"],
        use_flash=hp["use_flash"],
    )
    model = GPT(cfg).to(device)
    optimizer = make_optimizer(model, lr=hp["lr"], weight_decay=0.1)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    print(
        f"[Pretrain] Model: {model.count_parameters():,} params | "
        f"L={cfg.n_layer}, H={cfg.n_head} (KV={cfg.n_kv_head}), C={cfg.n_embd}, T={cfg.max_seq_len}"
    )
    print(f"[Pretrain] Expected initial random loss: ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.2f}\n")

    # 5. Pretraining loop
    best_val = float("inf")
    t_start = time.time()
    t_last = t_start
    tokens_per_step = hp["batch_size"] * hp["grad_accum"] * cfg.max_seq_len

    for step in range(hp["steps"] + 1):
        # Periodic evaluation + live text sample
        if step % hp["eval_interval"] == 0 or step == hp["steps"]:
            losses = estimate_loss(model, train_data, val_data, hp["batch_size"], cfg.max_seq_len, device)
            elapsed = time.time() - t_start
            print(
                f"step {step:4d}/{hp['steps']} | "
                f"train loss {losses['train']:.3f} | val loss {losses['val']:.3f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | elapsed {elapsed:.1f}s"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": asdict(cfg),
                        "tokenizer_path": str(tok_path),
                        "step": step,
                        "val_loss": best_val,
                    },
                    out_path,
                )

            if step > 0:
                prompt_ids = torch.tensor([tokenizer.encode("ROMEO:\n")], dtype=torch.long, device=device)
                sample_ids = model.generate(prompt_ids, max_new_tokens=60, temperature=0.8, top_k=40)[0].tolist()
                sample_text = tokenizer.decode(sample_ids, skip_special=True).replace("\n", "\\n")
                print(f"  sample -> {sample_text[:180]}")

            if step == hp["steps"]:
                break

        # Update learning rate according to warmup + cosine schedule
        lr = get_lr(step, hp["warmup_steps"], hp["steps"], hp["lr"], hp["min_lr"])
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)

        # Gradient accumulation: lets us simulate larger batch sizes on small GPUs/CPUs
        for _ in range(hp["grad_accum"]):
            x, y = get_batch(train_data, hp["batch_size"], cfg.max_seq_len, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = model(x, y)
                loss = loss / hp["grad_accum"]
            scaler.scale(loss).backward()

        # Clip gradient norm so a single bad batch can't blow up the weights
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 20:
            dt = (time.time() - t_last) / 20.0
            print(f"  [speed] {dt*1000:.1f} ms/step ({tokens_per_step / dt:,.0f} tok/s)")

    print(f"\n[Pretrain] Done! Best val loss: {best_val:.3f} | Saved checkpoint -> {out_path}")


if __name__ == "__main__":
    main()
