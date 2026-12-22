"""
tokenizer.py — Byte-Pair Encoding (BPE) Tokenizer from scratch.

HOW REAL LLMS SEE TEXT:
    LLMs never see raw letters or words. They only see integer IDs (tokens).
    1. Start with raw UTF-8 bytes (IDs 0..255). Every possible string in any
       language can be represented with zero "unknown token" errors.
    2. Repeatedly find the most frequent adjacent pair of IDs in the training
       text and mint a new token ID for that pair (256, 257, ...).
    3. Reserve a few special token IDs at the end for chat structure:
       <|bos|>, <|eos|>, <|user|>, <|assistant|>, <|end|>

    This is the exact algorithm behind GPT-2, GPT-4 (tiktoken), Llama 3,
    Claude, and Gemini — just smaller (e.g., vocab 512–4096 instead of 100k+).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# Special tokens used to turn a raw autocomplete model into a chat assistant.
SPECIAL_TOKENS = [
    "<|bos|>",        # Beginning of sequence
    "<|eos|>",        # End of sequence
    "<|user|>",       # Start of user turn
    "<|assistant|>",  # Start of assistant turn
    "<|end|>",        # End of a turn
]

# Pre-tokenization regex: splits text into word-like chunks (with leading space)
# so merges don't accidentally glue words across punctuation/newlines, and keeps
# single digits separate so arithmetic tokens stay clean and learnable.
PRETOKEN_PATTERN = re.compile(r""" ?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+|\s+""")


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`."""
    out: list[int] = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Minimal, readable byte-level BPE tokenizer with special chat tokens."""

    def __init__(self) -> None:
        # merges maps (token_a, token_b) -> merged_token_id, in creation order
        self.merges: dict[tuple[int, int], int] = {}
        # vocab maps token_id -> raw bytes (for decoding IDs back to text)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        self._register_special_tokens(start_id=256)

    def _register_special_tokens(self, start_id: int) -> None:
        self.special_to_id = {}
        self.id_to_special = {}
        for offset, tok in enumerate(SPECIAL_TOKENS):
            tid = start_id + offset
            self.special_to_id[tok] = tid
            self.id_to_special[tid] = tok

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_to_id)

    def special_id(self, name: str) -> int:
        return self.special_to_id[name]

    def train(self, text: str, vocab_size: int = 512, max_chars: int = 120_000) -> None:
        """
        Learn `vocab_size - 256 - len(SPECIAL_TOKENS)` BPE merge rules from `text`.

        We count frequencies on unique pre-tokenized chunks weighted by their
        occurrence count — mathematically identical to scanning the whole text,
        but ~20x faster in pure Python.
        """
        min_vocab = 256 + len(SPECIAL_TOKENS)
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size must be at least {min_vocab}")

        num_merges = vocab_size - min_vocab
        sample = text[:max_chars]

        # Count how often each pre-tokenized chunk appears
        chunk_counts = Counter(PRETOKEN_PATTERN.findall(sample))
        # Represent each unique chunk as a list of byte IDs alongside its count
        chunks: list[tuple[list[int], int]] = [
            (list(chunk.encode("utf-8")), count) for chunk, count in chunk_counts.items()
        ]

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for i in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for ids, count in chunks:
                for a, b in zip(ids, ids[1:]):
                    pair_counts[(a, b)] += count

            if not pair_counts:
                break

            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            new_id = 256 + i
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Apply the merge to every chunk
            chunks = [(_merge_pair(ids, best_pair, new_id), count) for ids, count in chunks]

        self._register_special_tokens(start_id=256 + len(self.merges))

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        if len(ids) < 2 or not self.merges:
            return ids

        # Always apply the earliest-learned merge available in this chunk
        while len(ids) >= 2:
            best_pair = None
            best_rank = float("inf")
            for pair in zip(ids, ids[1:]):
                rank = self.merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = _merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Convert text into a list of integer token IDs."""
        if not allow_special or not self.special_to_id:
            ids: list[int] = []
            for chunk in PRETOKEN_PATTERN.findall(text):
                ids.extend(self._encode_chunk(chunk.encode("utf-8")))
            return ids

        # Split around special tokens so they map to their exact dedicated IDs
        special_pattern = "(" + "|".join(re.escape(s) for s in self.special_to_id) + ")"
        parts = re.split(special_pattern, text)
        ids = []
        for part in parts:
            if not part:
                continue
            if part in self.special_to_id:
                ids.append(self.special_to_id[part])
            else:
                for chunk in PRETOKEN_PATTERN.findall(part):
                    ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        """Convert token IDs back into a UTF-8 string."""
        pieces: list[bytes] = []
        for tid in ids:
            if tid in self.id_to_special:
                if not skip_special:
                    pieces.append(self.id_to_special[tid].encode("utf-8"))
            elif tid in self.vocab:
                pieces.append(self.vocab[tid])
        return b"".join(pieces).decode("utf-8", errors="replace")

    def token_str(self, tid: int) -> str:
        """Pretty representation of a single token (useful for inspecting attention)."""
        if tid in self.id_to_special:
            return self.id_to_special[tid]
        return repr(self.vocab[tid].decode("utf-8", errors="replace"))[1:-1]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "bpe",
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "special_tokens": SPECIAL_TOKENS,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.merges = {}
        tok.vocab = {i: bytes([i]) for i in range(256)}
        for a, b, new_id in data["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok._register_special_tokens(start_id=256 + len(tok.merges))
        return tok


if __name__ == "__main__":
    # Quick self-test: run `uv run python tokenizer.py` to see BPE in action
    sample_path = Path("data/shakespeare.txt")
    text = sample_path.read_text(encoding="utf-8") if sample_path.exists() else (
        "To be, or not to be, that is the question. " * 200
    )
    tok = BPETokenizer()
    tok.train(text, vocab_size=512)

    demo = "<|user|> What is 14 + 27? <|end|><|assistant|> First Citizen: 41 <|end|>"
    encoded = tok.encode(demo)
    decoded = tok.decode(encoded)
    print(f"Vocab size: {tok.vocab_size} (256 bytes + {len(tok.merges)} merges + {len(SPECIAL_TOKENS)} special)")
    print(f"Original ({len(demo)} chars): {demo}")
    print(f"Tokens   ({len(encoded)} ids) : {[tok.token_str(i) for i in encoded]}")
    print(f"Decoded  (exact match={decoded == demo}): {decoded}")
