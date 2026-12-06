"""Token sampling strategies: greedy, temperature, top-k, top-p (nucleus), and repetition penalty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nanoinfer.layers import softmax
from nanoinfer.quant import FloatArray


@dataclass(frozen=True)
class SamplingParams:
    """Hyperparameters controlling autoregressive next-token sampling."""

    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    seed: int = 42


def sample_next_token(
    logits: FloatArray,
    history: list[int],
    params: SamplingParams,
    rng: np.random.Generator,
) -> int:
    """Sample the next token ID from a 1D logits vector."""
    scores = logits.astype(np.float32, copy=True)

    # Apply repetition penalty (Keskar et al., CTRL)
    if params.repetition_penalty != 1.0 and history:
        for tok in set(history):
            if 0 <= tok < scores.shape[0]:
                if scores[tok] > 0.0:
                    scores[tok] /= params.repetition_penalty
                else:
                    scores[tok] *= params.repetition_penalty

    # Greedy decoding
    if params.temperature <= 0.0:
        return int(np.argmax(scores))

    scores = scores / np.float32(params.temperature)

    # Top-k filtering
    if 0 < params.top_k < scores.shape[0]:
        top_k_idx = np.argpartition(scores, -params.top_k)[-params.top_k :]
        mask = np.full(scores.shape[0], np.float32(-1e9), dtype=np.float32)
        mask[top_k_idx] = scores[top_k_idx]
        scores = mask

    probs = softmax(scores, axis=-1)

    # Top-p (nucleus) filtering
    if 0.0 < params.top_p < 1.0:
        sorted_idx = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_idx]
        cum_probs = np.cumsum(sorted_probs)
        cutoff = int(np.searchsorted(cum_probs, params.top_p)) + 1
        keep_idx = sorted_idx[: max(1, cutoff)]
        filtered = np.zeros_like(probs)
        filtered[keep_idx] = probs[keep_idx]
        total = float(np.sum(filtered))
        if total > 0.0:
            probs = filtered / np.float32(total)

    probs_f64 = probs.astype(np.float64)
    probs_f64 /= np.sum(probs_f64)
    return int(rng.choice(scores.shape[0], p=probs_f64))
