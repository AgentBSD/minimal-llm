# Minimal Modern LLM from Scratch (Pretrain -> Chat SFT -> GRPO RL)

Zero videos. Zero textbook calculus. Zero hidden HuggingFace black boxes.  
This folder contains the **entire frontier LLM pipeline** in ~1,000 lines of readable PyTorch:

1. **Byte-Pair Encoding (BPE) Tokenizer** (`tokenizer.py`) — how raw text becomes token IDs
2. **Modern Transformer LLM** (`model.py`) — RMSNorm, RoPE, Grouped-Query Attention (GQA), SwiGLU, KV Cache
3. **Stage 1: Pretraining** (`train_pretrain.py`) — next-token prediction on raw text
4. **Stage 2: Chat SFT** (`train_sft.py`) — how a base autocomplete model becomes ChatGPT/Claude via role tokens + `-100` loss masking
5. **Stage 3: GRPO RL** (`train_rl_grpo.py`) — how DeepSeek-R1 / o1 learn to reason via verifiable Python rewards (zero human labels)
6. **Inference + Attention Heatmap** (`generate.py`) — text completion, chat CLI, and inspecting attention weights
7. **Break-It-On-Purpose Ablations** (`experiments.py`) — remove residuals, RMSNorm, or causal masking and watch what breaks
8. **Google Colab Notebook** (`train_on_colab.ipynb`) — run the exact same code at ~10M+ params on a Colab GPU

---

## Read the Code in This Exact Order

1. **`tokenizer.py`** (~160 lines) — See how strings turn into integers `[0..255]` + learned merges + special chat tokens.
2. **`model.py`** (~290 lines) — The brain. Read top-to-bottom:
   - `RMSNorm` -> keeps numbers from exploding/vanishing
   - `apply_rope` -> rotates Q & K so dot products know relative token distance
   - `CausalSelfAttention` -> the 4 lines that power all of modern AI:
     ```python
     att = (q @ k_att.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
     att = att.masked_fill(mask == 0, float("-inf"))
     att = F.softmax(att, dim=-1)
     y = att @ v_att
     ```
   - `SwiGLU` -> per-token MLP where facts/patterns live
   - `TransformerBlock` -> `x = x + attn(norm1(x))`, `x = x + mlp(norm2(x))`
   - `GPT.forward` & `GPT.generate` -> cross-entropy loss + autoregressive decoding with KV cache
3. **`train_pretrain.py`** — The 6-line training loop (sample batch -> forward -> zero_grad -> backward -> clip -> step) + cosine LR schedule.
4. **`train_sft.py`** — Focus on `encode_sft_example()`: same model, same cross-entropy, just `y = -100` on user tokens!
5. **`train_rl_grpo.py`** — Focus on the 4-step GRPO loop: rollout `G` answers -> Python verifier -> group-relative advantage -> clipped policy gradient + KL penalty.
6. **`experiments.py`** — Run controlled failures to build real ML debugging taste.

---

## Run Locally on Your CPU (Fast — Seconds to ~1 Minute)

Everything is already installed in `.venv` via `uv` (Python 3.12 + CPU-only PyTorch).

```bash
# Sanity-check the tokenizer and model shapes + KV cache
uv run python tokenizer.py
uv run python model.py

# Stage 1: Pretrain on TinyShakespeare (~45-90s on Ryzen 5 5600 CPU)
uv run python train_pretrain.py --preset cpu

# Generate text & visualize what tokens attend to what
uv run python generate.py --checkpoint checkpoints/pretrained.pt --prompt "ROMEO:\n"
uv run python generate.py --checkpoint checkpoints/pretrained.pt --prompt "To be or not to be" --inspect-attention

# Stage 2: Chat + Reasoning SFT (~30s on CPU)
uv run python train_sft.py --init checkpoints/pretrained.pt

# Stage 3: GRPO RL with Verifiable Rewards (~30s on CPU)
uv run python train_rl_grpo.py --init checkpoints/sft.pt

# Chat with your trained model!
uv run python generate.py --checkpoint checkpoints/rl_grpo.pt --mode chat

# Break the model on purpose (5 side-by-side ablations, ~20s on CPU)
uv run python experiments.py
```

---

## Scaling Up on Google Colab Pro (or Vast.ai GPU)

Your local RX 580 isn't supported by modern ROCm, so use **CPU locally** to read, edit, and debug code, and use **Google Colab** (`train_on_colab.ipynb`) or **Vast.ai** (`ssh vast`) when you want a real GPU run:

1. Open [Google Colab](https://colab.research.google.com/), upload `train_on_colab.ipynb`, and select **Runtime -> Change runtime type -> T4 / L4 / A100 GPU**.
2. Run the cells! It uses `--preset colab` (~10M params, FlashAttention, mixed precision) and includes an optional cell to swap TinyShakespeare for **TinyStories** (real English stories).

---

## Tensor Shapes Cheat Sheet (90% of ML Debugging)

| Symbol | Meaning | Example (CPU preset) |
|---|---|---|
| `B` | Batch size (parallel sequences) | `16` |
| `T` | Sequence length (tokens in context) | `128` |
| `C` | Embedding width (`n_embd`) | `128` |
| `H` | Attention heads (`n_head`) | `4` |
| `D` | Head dim (`C // H`) | `32` |
| `V` | Vocab size | `512` |

- Input token IDs `idx`: `(B, T)` integers
- Token embeddings `x`: `(B, T, C)` floats
- Queries `q`: `(B, H, T, D)`
- Attention scores `q @ k^T`: `(B, H, T, T)` — **this `T x T` matrix is why long context costs $O(T^2)$!**
- Output `logits`: `(B, T, V)` — raw unnormalized score for every next token
- `loss`: scalar `()` — cross-entropy ("how surprised was the model by the real next token?"). Random guessing = $\ln(V) \approx 6.24$ for $V=512$.

---

## Math: The 1-Sentence Meanings (Mapped to Code)

- **Dot product / Matmul** (`q @ k.transpose(-2, -1)`): Measures how similar two vectors are. Attention = compare every token with every past token, then mix.
- **Softmax** (`F.softmax(att, dim=-1)`): Turns arbitrary scores into probabilities that sum to 1.
- **Cross-entropy loss** (`F.cross_entropy`): $-\ln P(\text{true token})$. If the model assigns 100% probability to the right token, loss = 0. If it guesses uniformly among 512 tokens, loss = $\ln(512) \approx 6.24$.
- **Backpropagation** (`loss.backward()`): Computes one number per weight ("if I nudge this weight up slightly, does loss go up or down?").
- **AdamW** (`optimizer.step()`): Moves every weight downhill using a smoothed moving average of gradients, plus gentle weight decay.
- **KL Penalty** (`train_rl_grpo.py`): Measures how far the RL policy has drifted from the SFT reference model so RL can't cheat by outputting garbage.

---

## Brutal Next Exercises (Once You've Read & Run Everything)

1. **Close `model.py` and rewrite `CausalSelfAttention` from memory** until shapes match and `model.py` self-test passes. (Frontier lab interviews literally ask this.)
2. **Add Mixture of Experts (MoE):** Replace `SwiGLU` in `model.py` with a router `nn.Linear(C, num_experts)` that picks the top-2 experts per token.
3. **Add Hybrid Attention (2026 frontier trend):** Make odd layers use **sliding-window attention** (only attend to the last `W=32` tokens) and even layers use full attention, then compare val loss in `experiments.py`.
4. **Upgrade GRPO:** Change `train_rl_grpo.py` to train on 3-digit addition or multiplication (`a * b`), or train a mini **research agent** that automatically edits hyperparameters in `train_pretrain.py` and keeps changes that lower `val_loss`!
