"""Benchmark suite measuring KV-cache speedup and INT8/INT4 quantization trade-offs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from nanoinfer.config import ModelConfig, get_preset
from nanoinfer.model import TransformerModel
from nanoinfer.quant import FloatArray, QuantMode
from nanoinfer.sampler import SamplingParams


@dataclass(frozen=True)
class KVCacheBenchRow:
    gen_tokens: int
    no_cache_tps: float
    kv_cache_tps: float
    speedup: float
    no_cache_ms_per_tok: float
    kv_cache_ms_per_tok: float
    exact_match: bool


@dataclass(frozen=True)
class QuantBenchRow:
    mode: QuantMode
    linear_weight_kb: float
    compression_ratio: float
    tokens_per_sec: float
    logit_cosine_sim: float
    logit_rmse: float


@dataclass(frozen=True)
class BenchmarkReport:
    preset: str
    param_count: int
    kv_cache_results: list[KVCacheBenchRow]
    quant_results: list[QuantBenchRow]


def _cosine_similarity(a: FloatArray, b: FloatArray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 1.0
    return float(np.dot(a.reshape(-1), b.reshape(-1)) / denom)


def run_benchmarks(
    preset: str = "small",
    token_lengths: tuple[int, ...] = (32, 64, 96),
    seed: int = 42,
) -> BenchmarkReport:
    """Run KV-cache speedup and FP32/INT8/INT4 quantization benchmarks."""
    config: ModelConfig = get_preset(preset)
    base_model = TransformerModel.from_random(config, quant_mode="fp32", seed=seed)
    prompt = [1, 12, 34, 56, 78, 90, 21, 43]
    greedy = SamplingParams(temperature=0.0, seed=seed)

    # 1. KV-cache speedup benchmark across generation lengths
    kv_rows: list[KVCacheBenchRow] = []
    for n_tok in token_lengths:
        out_no_cache, st_no = base_model.generate(
            prompt, max_new_tokens=n_tok, sampling=greedy, use_cache=False
        )
        out_cached, st_kv = base_model.generate(
            prompt, max_new_tokens=n_tok, sampling=greedy, use_cache=True
        )
        speedup = st_kv.tokens_per_sec / max(st_no.tokens_per_sec, 1e-6)
        kv_rows.append(
            KVCacheBenchRow(
                gen_tokens=n_tok,
                no_cache_tps=round(st_no.tokens_per_sec, 1),
                kv_cache_tps=round(st_kv.tokens_per_sec, 1),
                speedup=round(speedup, 2),
                no_cache_ms_per_tok=round(st_no.decode_ms / max(n_tok, 1), 2),
                kv_cache_ms_per_tok=round(st_kv.decode_ms / max(n_tok, 1), 2),
                exact_match=(out_no_cache == out_cached),
            )
        )

    # 2. Quantization memory vs fidelity vs throughput benchmark
    ref_logits = base_model.forward(prompt)
    fp32_bytes = base_model.linear_weight_bytes
    quant_rows: list[QuantBenchRow] = []

    modes: tuple[QuantMode, ...] = ("fp32", "int8", "int4")
    for mode in modes:
        qmodel = base_model if mode == "fp32" else base_model.requantize(mode)
        q_logits = qmodel.forward(prompt)
        _, q_stats = qmodel.generate(prompt, max_new_tokens=48, sampling=greedy, use_cache=True)
        cos_sim = _cosine_similarity(ref_logits, q_logits)
        rmse = float(np.sqrt(np.mean((ref_logits - q_logits) ** 2)))
        compression = fp32_bytes / max(qmodel.linear_weight_bytes, 1)
        quant_rows.append(
            QuantBenchRow(
                mode=mode,
                linear_weight_kb=round(qmodel.linear_weight_bytes / 1024.0, 1),
                compression_ratio=round(compression, 2),
                tokens_per_sec=round(q_stats.tokens_per_sec, 1),
                logit_cosine_sim=round(cos_sim, 6),
                logit_rmse=round(rmse, 5),
            )
        )

    return BenchmarkReport(
        preset=preset,
        param_count=base_model.param_count,
        kv_cache_results=kv_rows,
        quant_results=quant_rows,
    )


def format_benchmark_report(report: BenchmarkReport, output_format: str = "markdown") -> str:
    """Format a BenchmarkReport as Markdown tables or JSON."""
    if output_format == "json":
        return json.dumps(asdict(report), indent=2)

    lines: list[str] = [
        f"### KV-Cache Speedup (`{report.preset}` — {report.param_count:,} params, FP32)",
        "",
        "| Generated Tokens | Without KV-Cache (tok/s) | With KV-Cache (tok/s) | Speedup | Latency (ms/tok) | Exact Match |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report.kv_cache_results:
        match_str = "YES" if r.exact_match else "NO"
        lines.append(
            f"| {r.gen_tokens} | {r.no_cache_tps:.1f} | {r.kv_cache_tps:.1f} | "
            f"**{r.speedup:.2f}x** | {r.no_cache_ms_per_tok:.2f} -> {r.kv_cache_ms_per_tok:.2f} | {match_str} |"
        )

    lines.extend(
        [
            "",
            f"### Weight Quantization (`{report.preset}` — KV-Cache Enabled, 48 Decode Tokens)",
            "",
            "| Precision | Linear Weight Memory | Compression | Decode Speed (tok/s) | Logit Cosine Sim | Logit RMSE |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for q in report.quant_results:
        lines.append(
            f"| `{q.mode}` | {q.linear_weight_kb:.1f} KB | **{q.compression_ratio:.2f}x** | "
            f"{q.tokens_per_sec:.1f} | {q.logit_cosine_sim:.6f} | {q.logit_rmse:.5f} |"
        )

    return "\n".join(lines)
