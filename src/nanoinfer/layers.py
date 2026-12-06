"""Core neural network primitives implemented from scratch in pure NumPy."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


def rms_norm(x: FloatArray, weight: FloatArray, eps: float = 1e-5) -> FloatArray:
    """Root Mean Square Layer Normalization: x / sqrt(mean(x^2) + eps) * weight."""
    variance = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(variance + np.float32(eps))
    return np.asarray((x * inv_rms) * weight, dtype=np.float32)


def silu(x: FloatArray) -> FloatArray:
    """Sigmoid Linear Unit (Swish): x * sigmoid(x)."""
    # Clip to prevent float32 overflow in exp(-x)
    clipped = np.clip(x, -60.0, 60.0)
    return np.asarray(x / (1.0 + np.exp(-clipped)), dtype=np.float32)


def softmax(x: FloatArray, axis: int = -1) -> FloatArray:
    """Numerically stable softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return np.asarray(exp_x / np.sum(exp_x, axis=axis, keepdims=True), dtype=np.float32)


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[FloatArray, FloatArray]:
    """Precompute cosine and sine rotary tables of shape (max_seq_len, head_dim // 2)."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / head_dim))
    positions = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(
    x: FloatArray,
    cos_table: FloatArray,
    sin_table: FloatArray,
    start_pos: int,
) -> FloatArray:
    """Apply Rotary Positional Embeddings to tensor `x` of shape (seq_len, n_heads, head_dim)."""
    seq_len = x.shape[0]
    cos = cos_table[start_pos : start_pos + seq_len, None, :]  # (seq_len, 1, half)
    sin = sin_table[start_pos : start_pos + seq_len, None, :]  # (seq_len, 1, half)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    out = np.empty_like(x, dtype=np.float32)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out
