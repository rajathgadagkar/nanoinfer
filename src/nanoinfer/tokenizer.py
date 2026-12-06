"""From-scratch Byte-Level BPE tokenizer with training, encoding, decoding, and JSON persistence."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def _get_pair_counts(ids: list[int]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for a, b in zip(ids, ids[1:], strict=False):
        counts[(a, b)] += 1
    return counts


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    merged: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class BPETokenizer:
    """Minimal byte-level Byte-Pair Encoding tokenizer (base vocab 0..255 + learned merges)."""

    def __init__(self, merges: dict[tuple[int, int], int] | None = None) -> None:
        self.merges: dict[tuple[int, int], int] = dict(merges) if merges else {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (p0, p1), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int = 320) -> BPETokenizer:
        """Train BPE merge rules from raw UTF-8 text up to `vocab_size` (>= 256)."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 for byte-level BPE.")
        ids = list(text.encode("utf-8"))
        merges: dict[tuple[int, int], int] = {}
        num_merges = vocab_size - 256

        for step in range(num_merges):
            counts = _get_pair_counts(ids)
            if not counts:
                break
            best_pair, best_freq = counts.most_common(1)[0]
            if best_freq < 2:
                break
            new_id = 256 + step
            ids = _merge_pair(ids, best_pair, new_id)
            merges[best_pair] = new_id

        return cls(merges=merges)

    def encode(self, text: str) -> list[int]:
        """Encode UTF-8 text into a list of BPE token IDs."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = _get_pair_counts(ids)
            best_pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = _merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode a sequence of BPE token IDs back into a UTF-8 string."""
        raw = b"".join(self.vocab.get(i, b"") for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        payload = {
            "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        data = json.loads(path.read_text(encoding="utf-8"))
        merges = {(int(p0), int(p1)): int(idx) for p0, p1, idx in data["merges"]}
        return cls(merges=merges)


_BUILTIN_CORPUS = (
    "Attention is all you need. Transformer inference relies on rotary positional embeddings, "
    "grouped-query attention, SwiGLU feed-forward networks, KV-caching, and weight quantization. "
    "KV-caching avoids recomputing key and value projections for past tokens, reducing decode "
    "complexity from quadratic to linear per generated token. INT8 and INT4 quantization compress "
    "model weights in memory while preserving output logit fidelity. "
) * 8


def default_tokenizer(vocab_size: int = 320) -> BPETokenizer:
    """Return a ready-to-use BPE tokenizer trained on the built-in technical corpus."""
    return BPETokenizer.train(_BUILTIN_CORPUS, vocab_size=vocab_size)
