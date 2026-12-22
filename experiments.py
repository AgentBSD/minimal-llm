"""
experiments.py — "Break It On Purpose" Ablation Lab.

WHY THIS EXISTS:
    Real ML intuition doesn't come from memorizing formulas — it comes from
    breaking ONE architectural piece at a time, predicting what will happen,
    and observing the exact failure mode.

    This script runs 5 short, controlled training experiments on CPU (~20s total):
      1. baseline       : Normal modern Transformer (RMSNorm + Residuals + Causal Mask)
      2. lr_too_high    : Learning rate 30x too large -> overshoots & diverges
      3. no_residuals   : Remove `x = x + ...` skip connections -> gradients vanish across depth
      4. no_rmsnorm     : Remove RMSNorm -> unstable activation magnitudes
      5. no_causal_mask : Remove future-token masking -> loss collapses to ~0 (CHEATING!),
                          because token t can read token t+1 directly — then generation is garbage!

USAGE:
    uv run python experiments.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig, make_optimizer
from tokenizer import BPETokenizer
from train_pretrain import estimate_loss, get_batch


def run_ablation(
    name: str,
    train_data: np.ndarray,
    val_data: np.ndarray,
    tokenizer: BPETokenizer,
    device: torch.device,
    *,
    lr: float = 1.5e-3,
    n_layer: int = 6,
    use_residual: bool = True,
    use_norm: bool = True,
    ablate_causal_mask: bool = False,
    steps: int = 120,
) -> dict[str, object]:
    torch.manual_seed(42)
    cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=64,
        n_layer=n_layer,
        n_head=4,
        n_kv_head=2,
        n_embd=96,
        dropout=0.0,
        use_flash=False,
        use_residual=use_residual,
        use_norm=use_norm,
        ablate_causal_mask=ablate_causal_mask,
    )
    model = GPT(cfg).to(device)
    optimizer = make_optimizer(model, lr=lr, weight_decay=0.05)

    t0 = time.time()
    diverged = False
    for _ in range(steps):
        x, y = get_batch(train_data, batch_size=16, seq_len=cfg.max_seq_len, device=device)
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(x, y)
        if not math.isfinite(loss.item()):
            diverged = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    if diverged:
        val_loss = float("nan")
        sample = "<DIVERGED: NaN/Inf>"
    else:
        losses = estimate_loss(model, train_data, val_data, batch_size=16, seq_len=cfg.max_seq_len, device=device, eval_batches=8)
        val_loss = losses["val"]
        prompt = torch.tensor([tokenizer.encode("ROMEO:\n")], dtype=torch.long, device=device)
        gen = model.generate(prompt, max_new_tokens=20, temperature=0.7, top_k=20)[0].tolist()
        sample = tokenizer.decode(gen, skip_special=True).replace("\n", "\\n")[:55]

    return {
        "name": name,
        "val_loss": val_loss,
        "time_s": time.time() - t0,
        "sample": sample,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path("data/shakespeare.txt")
    text = data_path.read_text(encoding="utf-8")

    # Reuse tokenizer if already trained, else train a quick one
    tok_path = Path("checkpoints/tokenizer.json")
    if tok_path.exists():
        tokenizer = BPETokenizer.load(tok_path)
    else:
        tokenizer = BPETokenizer()
        tokenizer.train(text, vocab_size=512)

    ids = np.array(tokenizer.encode(text[:200_000], allow_special=False), dtype=np.int32)
    split = int(0.9 * len(ids))
    train_data, val_data = ids[:split], ids[split:]

    print(f"Running 5 controlled ablations on {device} (6-layer Transformer, 120 steps each)...\n")

    specs = [
        ("1. baseline",       dict(lr=1.5e-3, use_residual=True,  use_norm=True,  ablate_causal_mask=False)),
        ("2. lr_too_high",    dict(lr=5.0e-2, use_residual=True,  use_norm=True,  ablate_causal_mask=False)),
        ("3. no_residuals",   dict(lr=1.5e-3, use_residual=False, use_norm=True,  ablate_causal_mask=False)),
        ("4. no_rmsnorm",     dict(lr=1.5e-3, use_residual=True,  use_norm=False, ablate_causal_mask=False)),
        ("5. no_causal_mask", dict(lr=1.5e-3, use_residual=True,  use_norm=True,  ablate_causal_mask=True)),
    ]

    results = []
    for name, kwargs in specs:
        res = run_ablation(name, train_data, val_data, tokenizer, device, **kwargs)
        results.append(res)
        print(f"Finished {name:18s} | val_loss={res['val_loss']:6.3f} | {res['time_s']:4.1f}s")

    print("\n" + "=" * 96)
    print(f"{'EXPERIMENT':<20} | {'VAL LOSS':>8} | {'SAMPLE OUTPUT (autoregressive generation)'}")
    print("-" * 96)
    for r in results:
        loss_str = f"{r['val_loss']:.3f}" if math.isfinite(r["val_loss"]) else "NaN"
        print(f"{r['name']:<20} | {loss_str:>8} | {r['sample']}")
    print("=" * 96)
    print(
        "\nKEY TAKEAWAYS:\n"
        "- lr_too_high    : Optimizer steps overshoot the valley; loss stalls high or explodes.\n"
        "- no_residuals   : Across 6 layers without `x = x + f(x)`, gradients shrink and learning stalls.\n"
        "- no_rmsnorm     : Without RMSNorm, activations drift in scale and training becomes worse/unstable.\n"
        "- no_causal_mask : Val loss looks 'amazing' (near 0!) ONLY because token t peeks at token t+1.\n"
        "                   At generation time there IS no future token, so output collapses! Classic silent ML bug."
    )


if __name__ == "__main__":
    main()
