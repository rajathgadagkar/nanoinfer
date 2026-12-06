"""Unit tests for the from-scratch BPE tokenizer and token sampler."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nanoinfer.sampler import SamplingParams, sample_next_token
from nanoinfer.tokenizer import BPETokenizer


def test_bpe_train_roundtrip_and_persistence(tmp_path: Path) -> None:
    corpus = "transformer attention kv-cache quantization transformer attention " * 10
    tok = BPETokenizer.train(corpus, vocab_size=290)
    assert tok.vocab_size > 256

    sample = "transformer quantization works!"
    ids = tok.encode(sample)
    assert len(ids) < len(sample.encode("utf-8"))
    assert tok.decode(ids) == sample

    save_path = tmp_path / "bpe.json"
    tok.save(save_path)
    reloaded = BPETokenizer.load(save_path)
    assert reloaded.encode(sample) == ids
    assert reloaded.decode(ids) == sample


def test_sampler_greedy_and_repetition_penalty() -> None:
    rng = np.random.default_rng(0)
    logits = np.array([1.0, 5.0, 4.0, 0.5], dtype=np.float32)

    greedy = SamplingParams(temperature=0.0)
    assert sample_next_token(logits, [], greedy, rng) == 1

    # Strong repetition penalty on token 1 should promote token 2
    penalized = SamplingParams(temperature=0.0, repetition_penalty=2.0)
    assert sample_next_token(logits, [1], penalized, rng) == 2
