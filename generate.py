"""
generate.py — Text Completion, Interactive Chat, and Attention Weight Inspector.

USAGE:
    # 1. Raw autocomplete from your pretrained model:
    uv run python generate.py --checkpoint checkpoints/pretrained.pt --prompt "ROMEO:\n"

    # 2. Chat with your SFT or GRPO model:
    uv run python generate.py --checkpoint checkpoints/rl_grpo.pt --mode chat

    # 3. Inspect what tokens are attending to what (visual attention matrix!):
    uv run python generate.py --checkpoint checkpoints/pretrained.pt --prompt "To be or not to be" --inspect-attention
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[GPT, BPETokenizer]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    # Ensure explicit attention is available if inspecting
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tokenizer = BPETokenizer.load(ckpt["tokenizer_path"])
    return model, tokenizer


@torch.no_grad()
def inspect_attention(model: GPT, tokenizer: BPETokenizer, prompt: str, device: torch.device, layer: int = 0, head: int = 0) -> None:
    """
    Run one forward pass with `return_attn=True` and print an ASCII heatmap of
    which past tokens (columns) each token (row) attends to.
    Notice the strict lower-triangular staircase — that's the causal mask in action!
    """
    ids = tokenizer.encode(prompt, allow_special=True)[:24]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    model(idx, return_attn=True)

    attn = model.blocks[layer].attn.last_attn_weights  # (1, H, T, T)
    assert attn is not None, "Attention weights were not captured."
    mat = attn[0, head]  # (T, T)
    tokens = [tokenizer.token_str(i)[:7] for i in ids]
    shades = " .:-=+*#%@"

    print(f"\n=== Attention Heatmap (Layer {layer}, Head {head}) ===")
    print("Rows = Query token ('looking back') | Cols = Key token ('attended to')\n")
    header = " " * 10 + " ".join(f"{t:>7}" for t in tokens)
    print(header)
    for r, tok in enumerate(tokens):
        cells = []
        for c in range(len(tokens)):
            w = float(mat[r, c].item())
            if c > r:
                cells.append("      .")
            else:
                bar = shades[min(len(shades) - 1, int(w * (len(shades) - 1) + 0.5))]
                cells.append(f"{w:5.2f}{bar} ")
        print(f"{tok:>8} | " + " ".join(cells))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text, chat, or inspect attention weights.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/pretrained.pt")
    parser.add_argument("--mode", choices=["complete", "chat"], default="complete")
    parser.add_argument("--prompt", type=str, default="ROMEO:\n")
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--inspect-attention", action="store_true")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--head", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model, tokenizer = load_model(ckpt_path, device)
    print(f"Loaded {ckpt_path} ({model.count_parameters():,} params) on {device}")

    if args.inspect_attention:
        inspect_attention(model, tokenizer, args.prompt, device, layer=args.layer, head=args.head)
        return

    if args.mode == "complete":
        ids = tokenizer.encode(args.prompt, allow_special=True)
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=args.max_tokens, temperature=args.temperature, top_k=args.top_k)
        print("\n--- Generated Output ---")
        print(tokenizer.decode(out[0].tolist(), skip_special=True))
        return

    # Interactive chat mode (for checkpoints/sft.pt or checkpoints/rl_grpo.pt)
    end_id = tokenizer.special_id("<|end|>")
    print("\nChat mode (type 'quit' to exit). Try: 'What is attention?' or 'Compute 14 + 23'\n")
    while True:
        try:
            user_msg = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg or user_msg.lower() in {"quit", "exit"}:
            break
        prompt = f"<|user|> {user_msg} <|end|><|assistant|> "
        idx = torch.tensor([tokenizer.encode(prompt, allow_special=True)], dtype=torch.long, device=device)
        out = model.generate(
            idx,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            stop_token_id=end_id,
        )
        reply = tokenizer.decode(out[0, idx.size(1) :].tolist(), skip_special=True)
        print(f"LLM > {reply}\n")


if __name__ == "__main__":
    main()
