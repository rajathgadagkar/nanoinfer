"""Unit tests verifying KV-cache numerical equivalence, GQA, and requantization."""

from __future__ import annotations

import numpy as np

from nanoinfer.config import ModelConfig, get_preset
from nanoinfer.model import KVCache, TransformerModel
from nanoinfer.sampler import SamplingParams


def test_kv_cache_matches_full_recomputation_logits() -> None:
    config = get_preset("tiny")
    model = TransformerModel.from_random(config, quant_mode="fp32", seed=123)
    tokens = [5, 19, 42, 7, 101, 33, 88]

    # Full uncached forward pass
    logits_full = model.forward(tokens, start_pos=0, kv_cache=None)

    # Incremental prefill + token-by-token KV-cached decode
    cache = KVCache(config)
    logits_prefill = model.forward(tokens[:4], start_pos=0, kv_cache=cache)
    assert np.allclose(logits_full[:4], logits_prefill, atol=1e-4)

    for pos in range(4, len(tokens)):
        step_logits = model.forward([tokens[pos]], start_pos=pos, kv_cache=cache)
        assert np.allclose(logits_full[pos], step_logits[0], atol=1e-4)


def test_kv_cache_greedy_generation_exact_match() -> None:
    config = ModelConfig(
        vocab_size=256,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=1,  # Multi-Query Attention (MQA)
        hidden_dim=128,
        max_seq_len=128,
    )
    model = TransformerModel.from_random(config, quant_mode="fp32", seed=9)
    greedy = SamplingParams(temperature=0.0, seed=9)
    prompt = [1, 2, 3, 4, 5]

    seq_uncached, _ = model.generate(prompt, max_new_tokens=16, sampling=greedy, use_cache=False)
    seq_cached, _ = model.generate(prompt, max_new_tokens=16, sampling=greedy, use_cache=True)
    assert seq_uncached == seq_cached


def test_requantize_reduces_linear_memory() -> None:
    model_fp32 = TransformerModel.from_random(get_preset("tiny"), quant_mode="fp32", seed=42)
    model_int8 = model_fp32.requantize("int8")
    model_int4 = model_fp32.requantize("int4")

    assert model_fp32.linear_weight_bytes / model_int8.linear_weight_bytes > 3.8
    assert model_fp32.linear_weight_bytes / model_int4.linear_weight_bytes > 6.0
