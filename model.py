"""
model.py — Modern Decoder-Only Transformer LLM from scratch (~280 lines).

WHAT THIS IS:
    This is the exact core architecture powering modern LLMs (GPT, Claude,
    Gemini, Llama 3, Qwen, DeepSeek) — stripped down to pure, readable PyTorch.

    Every tensor shape is annotated inline:
        B = batch size       (how many independent sequences we process in parallel)
        T = sequence length  (how many tokens in each sequence, <= max_seq_len)
        C = embedding dim    (size of the vector representing each token, n_embd)
        H = number of attention heads (n_head)
        D = head dimension   (C // H)

    MODERN UPGRADES OVER 2018 GPT-2 (nanoGPT):
        1. RMSNorm instead of LayerNorm      (simpler, faster, no mean/bias)
        2. RoPE (Rotary Position Embeddings) (encodes relative distance in Q, K)
        3. GQA (Grouped-Query Attention)     (fewer K/V heads -> smaller KV cache)
        4. SwiGLU MLP instead of GELU MLP    (gated FFN, consistently lower loss)
        5. KV Cache for generation           (O(T) per new token instead of O(T^2))

    To study classic GPT-2 behavior, notice every piece is still the same
    fundamental loop: Embed -> [Norm -> Attention -> Residual -> Norm -> MLP -> Residual] x N -> Logits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 512      # Number of distinct tokens in the tokenizer
    max_seq_len: int = 128     # Context window length (T <= max_seq_len)
    n_layer: int = 4           # Number of stacked Transformer blocks (depth)
    n_head: int = 4            # Number of Query attention heads
    n_kv_head: int = 4         # Number of Key/Value heads (< n_head enables GQA!)
    n_embd: int = 128          # Vector width of each token (C)
    dropout: float = 0.0       # Regularization during training

    # --- Study / Ablation switches (used by experiments.py to break the model!) ---
    use_flash: bool = False          # True = PyTorch fused SDPA; False = explicit Q@K^T math
    use_norm: bool = True            # Turn False to see training destabilize without RMSNorm
    use_residual: bool = True        # Turn False to see gradients vanish without skip connections
    ablate_causal_mask: bool = False # Turn True to let tokens cheat by reading the future!


# =============================================================================
# 1. RMSNorm: Keeps activations at a healthy scale (unit RMS) so gradients stay stable
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # Learnable per-channel scale (initialized to 1.0)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> divide each token vector by its Root Mean Square
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


# =============================================================================
# 2. RoPE (Rotary Position Embeddings): Encodes token positions by rotating Q & K
# =============================================================================
def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cos/sin tables for RoPE.
    Intuition: pair up adjacent dimensions of Q and K as 2D points and rotate
    position `t` by angle `t * freq`. When you take the dot product `q_t · k_s`,
    the rotation math makes the result depend ONLY on relative distance `(t - s)`!
    """
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    # Different dimension pairs rotate at different speeds (fast = local, slow = long-range)
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Rotate Q or K tensor `x` of shape (B, H, T, D) using cos/sin of shape (T, D/2).
    2D rotation of (x1, x2) by angle θ: (x1*cos - x2*sin, x1*sin + x2*cos).
    """
    # Split head_dim into even/odd pairs
    x1 = x[..., 0::2]  # (B, H, T, D/2)
    x2 = x[..., 1::2]  # (B, H, T, D/2)
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin = sin.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    out_even = x1 * cos - x2 * sin
    out_odd = x1 * sin + x2 * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


# =============================================================================
# 3. Causal Self-Attention: Every token asks "which past tokens are relevant to me?"
# =============================================================================
class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
        assert config.n_head % config.n_kv_head == 0

        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = config.n_head // config.n_kv_head  # >1 when using GQA
        self.head_dim = config.n_embd // config.n_head
        self.use_flash = config.use_flash
        self.ablate_causal_mask = config.ablate_causal_mask
        self.dropout = config.dropout

        # Linear projections: turn each token vector into Query, Key, and Value
        # - Query (Q): "what am I looking for?"
        # - Key   (K): "what information do I contain?"
        # - Value (V): "what information will I pass forward if selected?"
        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular mask: token at position t can only attend to positions <= t
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer("causal_mask", mask, persistent=False)

        # Saved on demand for attention inspection in generate.py
        self.last_attn_weights: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape

        # Project and reshape to (B, num_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Apply RoPE positional rotation to Q and K (NOT V)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # KV Cache: during generation, append new K/V to cached past K/V
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)  # (B, n_kv_head, T_total, D)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v)

        # GQA: if fewer KV heads than Q heads, repeat KV heads to match Q heads
        if self.n_rep > 1:
            k_att = k.repeat_interleave(self.n_rep, dim=1)
            v_att = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_att, v_att = k, v

        # --- THE CORE EQUATION OF ALL MODERN AI: Attention(Q, K, V) = softmax(Q K^T / sqrt(D)) V ---
        if self.use_flash and not return_attn and not self.ablate_causal_mask and past_kv is None:
            # Fast fused kernel (FlashAttention on modern NVIDIA GPUs)
            y = F.scaled_dot_product_attention(
                q, k_att, v_att,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Explicit step-by-step math (identical result, easy to read and inspect!)
            T_q = q.size(2)
            T_k = k_att.size(2)
            # 1. Similarity score between every query and every key: (B, H, T_q, T_k)
            #    Dividing by sqrt(head_dim) keeps dot products from exploding as D grows.
            att = (q @ k_att.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

            # 2. Causal mask: set future positions to -infinity so softmax gives them 0% weight
            if not self.ablate_causal_mask and T_q > 1:
                # Handles both fresh forward (T_q == T_k) and chunked KV cache
                mask = self.causal_mask[T_k - T_q : T_k, :T_k]
                att = att.masked_fill(mask == 0, float("-inf"))

            # 3. Softmax turns raw similarity scores into probabilities summing to 1
            att = F.softmax(att, dim=-1)
            if return_attn:
                self.last_attn_weights = att.detach().cpu()
            att = self.attn_dropout(att)

            # 4. Weighted mix of Values: (B, H, T_q, T_k) @ (B, H, T_k, D) -> (B, H, T_q, D)
            y = att @ v_att

        # Recombine all heads back into (B, T, C) and mix across heads with out_proj
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.out_proj(y))
        return y, present_kv


# =============================================================================
# 4. SwiGLU MLP: Per-token "thinking" layer (where facts & patterns are stored)
# =============================================================================
class SwiGLU(nn.Module):
    """
    Attention moves information BETWEEN tokens.
    MLP processes information WITHIN each token independently.

    SwiGLU(x) = down( silu(gate(x)) * up(x) )
    Uses a hidden width of ~8/3 * C (rounded to a multiple of 32) so total
    parameters match a classic 4 * C MLP while performing better.
    """
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden_dim = int(config.n_embd * 8 / 3)
        hidden_dim = ((hidden_dim + 31) // 32) * 32  # clean multiple of 32 for GPU efficiency
        self.gate_proj = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


# =============================================================================
# 5. Transformer Block: Attention + MLP wrapped in Pre-Norm Residual Connections
# =============================================================================
class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.n_embd) if config.use_norm else nn.Identity()
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.n_embd) if config.use_norm else nn.Identity()
        self.mlp = SwiGLU(config)
        self.use_residual = config.use_residual

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # Residual connection (`x = x + ...`): gives gradients a direct highway
        # from the loss all the way back to the first layer.
        attn_out, present_kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv, return_attn=return_attn)
        x = (x + attn_out) if self.use_residual else attn_out

        mlp_out = self.mlp(self.norm2(x))
        x = (x + mlp_out) if self.use_residual else mlp_out
        return x, present_kv


# =============================================================================
# 6. Full GPT Model
# =============================================================================
class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        # Lookup table: converts integer token ID -> dense vector of size C
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.norm_f = RMSNorm(config.n_embd) if config.use_norm else nn.Identity()

        # Output projection: converts final token vector (C) -> score for every token in vocab
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: input embedding table and output classifier share the same matrix.
        # Saves parameters and improves small-model generalization.
        self.lm_head.weight = self.tok_emb.weight

        # Precompute RoPE cos/sin tables once and store as non-trainable buffers
        head_dim = config.n_embd // config.n_head
        cos, sin = precompute_rope_freqs(head_dim, config.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Careful weight initialization (critical so initial loss starts near ln(vocab_size))
        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layer) (GPT-2 trick)
        residual_scale = 0.02 / math.sqrt(2 * config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_scale)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=residual_scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        # Count unique parameters (don't double-count tied weights)
        return sum(p.numel() for p in set(self.parameters()))

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
        """
        idx:     (B, T) integer token IDs
        targets: (B, T) next-token IDs to predict (use -100 on positions to ignore in loss!)
        """
        B, T = idx.shape
        start_pos = past_kvs[0][0].size(2) if past_kvs is not None else 0
        assert start_pos + T <= self.config.max_seq_len, (
            f"Sequence length {start_pos + T} exceeds max_seq_len {self.config.max_seq_len}"
        )

        # Slice RoPE angles for the current token positions
        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]

        x = self.drop(self.tok_emb(idx))  # (B, T, C)
        present_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, present_kv = block(x, cos, sin, past_kv=layer_past, return_attn=return_attn)
            present_kvs.append(present_kv)

        x = self.norm_f(x)         # (B, T, C)
        logits = self.lm_head(x)   # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy loss = "how surprised is the model by the true next token?"
            # Lower is better. Random guessing on vocab V gives loss = ln(V).
            # ignore_index=-100 lets SFT mask out user-prompt tokens from the loss!
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )

        return logits, loss, present_kvs

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        stop_token_id: int | None = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """
        Autoregressive generation: predict 1 token, append it, repeat.
        With `use_kv_cache=True`, we only run the full prompt once ("prefill"),
        then feed 1 token at a time ("decode") reusing cached K/V tensors.
        """
        self.eval()
        past_kvs = None

        for _ in range(max_new_tokens):
            if idx.size(1) >= self.config.max_seq_len:
                # Sliding crop if we hit the context window limit (clears cache)
                idx_cond = idx[:, -(self.config.max_seq_len - 1) :]
                past_kvs = None
            elif use_kv_cache and past_kvs is not None:
                # Decode step: only feed the single newest token!
                idx_cond = idx[:, -1:]
            else:
                # Prefill step: feed the whole prompt
                idx_cond = idx

            logits, _, past_kvs = self(idx_cond, past_kvs=past_kvs if use_kv_cache else None)
            logits = logits[:, -1, :]  # Take predictions for the last position: (B, vocab_size)

            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k < logits.size(-1):
                    top_vals, _ = torch.topk(logits, top_k)
                    logits = logits.masked_fill(logits < top_vals[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)

            if stop_token_id is not None and (next_id == stop_token_id).all():
                break

        return idx


def make_optimizer(model: GPT, lr: float, weight_decay: float = 0.1) -> torch.optim.AdamW:
    """
    Split parameters into decayed (2D weight matrices) vs non-decayed (1D norms).
    Decaying RMSNorm gains hurts performance; decaying matmul weights prevents overfitting.
    """
    decay_params = []
    nodecay_params = []
    seen = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


if __name__ == "__main__":
    # Quick sanity check: verify shapes, loss ~ ln(vocab_size), and KV-cache equivalence!
    cfg = GPTConfig(vocab_size=512, max_seq_len=64, n_layer=4, n_head=4, n_kv_head=2, n_embd=128)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss, _ = model(x, y)
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Logits shape: {tuple(logits.shape)} (expected (2, 16, {cfg.vocab_size}))")
    print(f"Initial loss: {loss.item():.3f} (random guessing = ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.3f})")

    # Verify KV cache produces identical greedy output to uncached forward pass
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out_cached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_kv_cache=True)
    out_uncached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_kv_cache=False)
    assert torch.equal(out_cached, out_uncached), "KV cache mismatch!"
    print("KV cache check passed: cached and uncached generation match bit-for-bit.")
