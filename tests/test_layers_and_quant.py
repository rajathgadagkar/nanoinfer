"""Unit tests for core math layers (RMSNorm, RoPE, Softmax) and INT8/INT4 quantization."""

from __future__ import annotations

import numpy as np

from nanoinfer.layers import apply_rope, precompute_rope_freqs, rms_norm, softmax
from nanoinfer.quant import FP32Linear, Int4Linear, Int8Linear


def test_rms_norm_unit_rms() -> None:
    x = np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)
    w = np.ones(4, dtype=np.float32)
    y = rms_norm(x, w, eps=1e-6)
    rms = float(np.sqrt(np.mean(y * y)))
    assert np.isclose(rms, 1.0, atol=1e-4)


def test_rope_preserves_vector_norms() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 4, 32)).astype(np.float32)
    cos, sin = precompute_rope_freqs(head_dim=32, max_seq_len=64)
    rotated = apply_rope(x, cos, sin, start_pos=5)

    orig_norms = np.linalg.norm(x, axis=-1)
    rot_norms = np.linalg.norm(rotated, axis=-1)
    assert np.allclose(orig_norms, rot_norms, atol=1e-5)


def test_softmax_numerical_stability() -> None:
    x = np.array([1000.0, 1001.0, 999.0], dtype=np.float32)
    p = softmax(x)
    assert np.all(np.isfinite(p))
    assert np.isclose(float(np.sum(p)), 1.0, atol=1e-6)


def test_int8_and_int4_quantization_compression_and_fidelity() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.1, size=(128, 128)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(4, 128)).astype(np.float32)

    fp32 = FP32Linear(w)
    int8 = Int8Linear(w)
    int4 = Int4Linear(w, group_size=32)

    # Verify memory compression ratios
    assert fp32.nbytes / int8.nbytes > 3.8
    assert fp32.nbytes / int4.nbytes > 6.0

    y_ref = fp32.forward(x)
    y_i8 = int8.forward(x)
    y_i4 = int4.forward(x)

    cos_i8 = float(
        np.dot(y_ref.ravel(), y_i8.ravel()) / (np.linalg.norm(y_ref) * np.linalg.norm(y_i8))
    )
    cos_i4 = float(
        np.dot(y_ref.ravel(), y_i4.ravel()) / (np.linalg.norm(y_ref) * np.linalg.norm(y_i4))
    )
    assert cos_i8 > 0.999
    assert cos_i4 > 0.985
