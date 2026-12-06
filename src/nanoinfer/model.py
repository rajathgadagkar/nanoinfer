"""Decoder-only Transformer model with Grouped-Query Attention, SwiGLU, RoPE, and KV-Caching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from nanoinfer.config import ModelConfig
from nanoinfer.layers import apply_rope, precompute_rope_freqs, rms_norm, silu, softmax
from nanoinfer.quant import FloatArray, LinearLayer, QuantMode, quantize_linear
from nanoinfer.sampler import SamplingParams, sample_next_token


class KVCache:
    """Pre-allocated contiguous Key/Value cache across all Transformer layers."""

    def __init__(self, config: ModelConfig) -> None:
        shape = (config.n_layers, config.max_seq_len, config.n_kv_heads, config.head_dim)
        self.keys: FloatArray = np.zeros(shape, dtype=np.float32)
        self.values: FloatArray = np.zeros(shape, dtype=np.float32)
        self.seq_len: int = 0

    def update(
        self,
        layer_idx: int,
        start_pos: int,
        k: FloatArray,
        v: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Write new K/V slice at [start_pos : start_pos + chunk] and return full prefix."""
        chunk = k.shape[0]
        end_pos = start_pos + chunk
        self.keys[layer_idx, start_pos:end_pos] = k
        self.values[layer_idx, start_pos:end_pos] = v
        if end_pos > self.seq_len:
            self.seq_len = end_pos
        return self.keys[layer_idx, :end_pos], self.values[layer_idx, :end_pos]

    def reset(self) -> None:
        self.keys.fill(0.0)
        self.values.fill(0.0)
        self.seq_len = 0

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.values.nbytes)


@dataclass
class TransformerBlock:
    """Single Transformer decoder layer: RMSNorm -> GQA + RoPE -> RMSNorm -> SwiGLU."""

    attn_norm: FloatArray
    wq: LinearLayer
    wk: LinearLayer
    wv: LinearLayer
    wo: LinearLayer
    ffn_norm: FloatArray
    w_gate: LinearLayer
    w_up: LinearLayer
    w_down: LinearLayer

    def forward(
        self,
        x: FloatArray,
        layer_idx: int,
        start_pos: int,
        cos_table: FloatArray,
        sin_table: FloatArray,
        config: ModelConfig,
        kv_cache: KVCache | None = None,
    ) -> FloatArray:
        seq_len = x.shape[0]
        h = rms_norm(x, self.attn_norm, config.norm_eps)

        # Project Q, K, V
        q: FloatArray = self.wq.forward(h).reshape(seq_len, config.n_heads, config.head_dim)
        k: FloatArray = self.wk.forward(h).reshape(seq_len, config.n_kv_heads, config.head_dim)
        v: FloatArray = self.wv.forward(h).reshape(seq_len, config.n_kv_heads, config.head_dim)

        # Apply RoPE at absolute token positions [start_pos, start_pos + seq_len)
        q = apply_rope(q, cos_table, sin_table, start_pos)
        k = apply_rope(k, cos_table, sin_table, start_pos)

        # Update or bypass KV-cache
        if kv_cache is not None:
            k_full, v_full = kv_cache.update(layer_idx, start_pos, k, v)
        else:
            k_full, v_full = k, v

        total_len = k_full.shape[0]

        # Expand K/V heads for Grouped-Query Attention (GQA)
        if config.kv_repeats > 1:
            k_attn = np.repeat(k_full, config.kv_repeats, axis=1)
            v_attn = np.repeat(v_full, config.kv_repeats, axis=1)
        else:
            k_attn = k_full
            v_attn = v_full

        # Transpose to (n_heads, seq_len, head_dim) for batched matmul
        q_t = np.transpose(q, (1, 0, 2))
        k_t = np.transpose(k_attn, (1, 0, 2))
        v_t = np.transpose(v_attn, (1, 0, 2))

        scale = np.float32(1.0 / np.sqrt(config.head_dim))
        scores = (
            np.matmul(q_t, np.transpose(k_t, (0, 2, 1))) * scale
        )  # (n_heads, seq_len, total_len)

        # Causal mask when processing multiple query tokens (prefill or uncached forward)
        if seq_len > 1:
            q_pos = np.arange(start_pos, start_pos + seq_len)[:, None]
            k_pos = np.arange(total_len)[None, :]
            mask = np.where(k_pos > q_pos, np.float32(-1e9), np.float32(0.0))
            scores = scores + mask[None, :, :]

        attn_weights = softmax(scores, axis=-1)
        attn_out = np.matmul(attn_weights, v_t)  # (n_heads, seq_len, head_dim)
        attn_out = np.transpose(attn_out, (1, 0, 2)).reshape(seq_len, config.dim)

        # Residual connection 1
        x = x + self.wo.forward(attn_out)

        # SwiGLU Feed-Forward Network + Residual connection 2
        h_ffn = rms_norm(x, self.ffn_norm, config.norm_eps)
        ffn_hidden = silu(self.w_gate.forward(h_ffn)) * self.w_up.forward(h_ffn)
        x = x + self.w_down.forward(ffn_hidden)
        return np.asarray(x, dtype=np.float32)

    @property
    def nbytes(self) -> int:
        return int(
            self.attn_norm.nbytes
            + self.ffn_norm.nbytes
            + self.wq.nbytes
            + self.wk.nbytes
            + self.wv.nbytes
            + self.wo.nbytes
            + self.w_gate.nbytes
            + self.w_up.nbytes
            + self.w_down.nbytes
        )


@dataclass(frozen=True)
class GenerationStats:
    """Telemetry recorded during autoregressive generation."""

    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    tokens_per_sec: float
    use_cache: bool
    quant_mode: QuantMode


class TransformerModel:
    """Complete pure-NumPy decoder-only Transformer with KV-cache and INT8/INT4 support."""

    def __init__(
        self,
        config: ModelConfig,
        tok_embeddings: FloatArray,
        layers: list[TransformerBlock],
        final_norm: FloatArray,
        lm_head: LinearLayer,
        quant_mode: QuantMode = "fp32",
    ) -> None:
        self.config = config
        self.tok_embeddings = np.ascontiguousarray(tok_embeddings, dtype=np.float32)
        self.layers = layers
        self.final_norm = np.ascontiguousarray(final_norm, dtype=np.float32)
        self.lm_head = lm_head
        self.quant_mode = quant_mode
        self.cos_table, self.sin_table = precompute_rope_freqs(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

    @classmethod
    def from_random(
        cls,
        config: ModelConfig,
        quant_mode: QuantMode = "fp32",
        seed: int = 42,
    ) -> TransformerModel:
        """Initialize a reproducible random Transformer model with scaled Xavier/Normal weights."""
        rng = np.random.default_rng(seed)
        scale = float(1.0 / np.sqrt(config.dim))

        def rand_weight(out_dim: int, in_dim: int) -> FloatArray:
            return rng.normal(0.0, scale, size=(out_dim, in_dim)).astype(np.float32)

        tok_emb = rng.normal(0.0, scale, size=(config.vocab_size, config.dim)).astype(np.float32)
        layers: list[TransformerBlock] = []
        for _ in range(config.n_layers):
            layers.append(
                TransformerBlock(
                    attn_norm=np.ones(config.dim, dtype=np.float32),
                    wq=quantize_linear(rand_weight(config.dim, config.dim), quant_mode),
                    wk=quantize_linear(rand_weight(config.kv_dim, config.dim), quant_mode),
                    wv=quantize_linear(rand_weight(config.kv_dim, config.dim), quant_mode),
                    wo=quantize_linear(rand_weight(config.dim, config.dim), quant_mode),
                    ffn_norm=np.ones(config.dim, dtype=np.float32),
                    w_gate=quantize_linear(rand_weight(config.hidden_dim, config.dim), quant_mode),
                    w_up=quantize_linear(rand_weight(config.hidden_dim, config.dim), quant_mode),
                    w_down=quantize_linear(rand_weight(config.dim, config.hidden_dim), quant_mode),
                )
            )

        final_norm = np.ones(config.dim, dtype=np.float32)
        lm_head_weight = (
            tok_emb if config.tie_embeddings else rand_weight(config.vocab_size, config.dim)
        )
        lm_head = quantize_linear(lm_head_weight, quant_mode)

        return cls(
            config=config,
            tok_embeddings=tok_emb,
            layers=layers,
            final_norm=final_norm,
            lm_head=lm_head,
            quant_mode=quant_mode,
        )

    def requantize(self, target_mode: QuantMode) -> TransformerModel:
        """Return a new model with all linear weights converted to `target_mode` (fp32/int8/int4)."""
        new_layers = [
            TransformerBlock(
                attn_norm=layer.attn_norm.copy(),
                wq=quantize_linear(layer.wq.dequantize(), target_mode),
                wk=quantize_linear(layer.wk.dequantize(), target_mode),
                wv=quantize_linear(layer.wv.dequantize(), target_mode),
                wo=quantize_linear(layer.wo.dequantize(), target_mode),
                ffn_norm=layer.ffn_norm.copy(),
                w_gate=quantize_linear(layer.w_gate.dequantize(), target_mode),
                w_up=quantize_linear(layer.w_up.dequantize(), target_mode),
                w_down=quantize_linear(layer.w_down.dequantize(), target_mode),
            )
            for layer in self.layers
        ]
        new_head = quantize_linear(self.lm_head.dequantize(), target_mode)
        return TransformerModel(
            config=self.config,
            tok_embeddings=self.tok_embeddings.copy(),
            layers=new_layers,
            final_norm=self.final_norm.copy(),
            lm_head=new_head,
            quant_mode=target_mode,
        )

    def forward(
        self,
        token_ids: list[int] | NDArray[np.int64],
        start_pos: int = 0,
        kv_cache: KVCache | None = None,
    ) -> FloatArray:
        """Run forward pass and return logits of shape (seq_len, vocab_size)."""
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("token_ids must be a non-empty 1D sequence.")
        if start_pos + ids.size > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {start_pos + ids.size} exceeds max_seq_len ({self.config.max_seq_len})."
            )

        x: FloatArray = self.tok_embeddings[ids]
        for idx, layer in enumerate(self.layers):
            x = layer.forward(
                x=x,
                layer_idx=idx,
                start_pos=start_pos,
                cos_table=self.cos_table,
                sin_table=self.sin_table,
                config=self.config,
                kv_cache=kv_cache,
            )

        x = rms_norm(x, self.final_norm, self.config.norm_eps)
        return self.lm_head.forward(x)

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 32,
        sampling: SamplingParams | None = None,
        use_cache: bool = True,
        eos_token_id: int | None = None,
    ) -> tuple[list[int], GenerationStats]:
        """Autoregressively generate tokens with optional KV-caching and timing telemetry."""
        import time

        if not prompt_ids:
            raise ValueError("prompt_ids must contain at least one token.")

        params = sampling or SamplingParams()
        rng = np.random.default_rng(params.seed)
        generated: list[int] = list(prompt_ids)
        kv_cache = KVCache(self.config) if use_cache else None

        # Prefill phase
        t0 = time.perf_counter()
        logits = self.forward(generated, start_pos=0, kv_cache=kv_cache)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        # Decode phase
        t_decode_start = time.perf_counter()
        new_count = 0
        for _ in range(max_new_tokens):
            if len(generated) >= self.config.max_seq_len:
                break
            next_tok = sample_next_token(logits[-1], generated, params, rng)
            generated.append(next_tok)
            new_count += 1
            if eos_token_id is not None and next_tok == eos_token_id:
                break
            if new_count >= max_new_tokens or len(generated) >= self.config.max_seq_len:
                break

            if use_cache:
                logits = self.forward([next_tok], start_pos=len(generated) - 1, kv_cache=kv_cache)
            else:
                logits = self.forward(generated, start_pos=0, kv_cache=None)

        decode_ms = (time.perf_counter() - t_decode_start) * 1000.0
        total_sec = max((prefill_ms + decode_ms) / 1000.0, 1e-9)
        decode_sec = max(decode_ms / 1000.0, 1e-9)
        tps = new_count / decode_sec if new_count > 1 else new_count / total_sec

        stats = GenerationStats(
            prompt_tokens=len(prompt_ids),
            generated_tokens=new_count,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            tokens_per_sec=round(tps, 2),
            use_cache=use_cache,
            quant_mode=self.quant_mode,
        )
        return generated, stats

    @property
    def weight_bytes(self) -> int:
        """Total stored weight memory in bytes (including embeddings, norms, and quant scales)."""
        total = int(self.tok_embeddings.nbytes + self.final_norm.nbytes)
        if not self.config.tie_embeddings or self.quant_mode != "fp32":
            total += self.lm_head.nbytes
        total += sum(layer.nbytes for layer in self.layers)
        return total

    @property
    def linear_weight_bytes(self) -> int:
        """Memory of quantized/FP32 linear projection matrices alone."""
        total = self.lm_head.nbytes
        for layer in self.layers:
            total += (
                layer.wq.nbytes
                + layer.wk.nbytes
                + layer.wv.nbytes
                + layer.wo.nbytes
                + layer.w_gate.nbytes
                + layer.w_up.nbytes
                + layer.w_down.nbytes
            )
        return total

    @property
    def param_count(self) -> int:
        c = self.config
        per_layer = (
            c.dim * c.dim  # wq
            + c.kv_dim * c.dim  # wk
            + c.kv_dim * c.dim  # wv
            + c.dim * c.dim  # wo
            + c.hidden_dim * c.dim  # w_gate
            + c.hidden_dim * c.dim  # w_up
            + c.dim * c.hidden_dim  # w_down
            + 2 * c.dim  # norms
        )
        emb = c.vocab_size * c.dim
        head = 0 if c.tie_embeddings else c.vocab_size * c.dim
        return emb + head + c.n_layers * per_layer + c.dim
