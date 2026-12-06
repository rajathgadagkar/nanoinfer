# nanoinfer

[![CI](https://github.com/rajathgadagkar/nanoinfer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rajathgadagkar/nanoinfer/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Type Checked: mypy strict](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy-lang.org/)
[![Linted with Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)

**Minimal from-scratch Transformer inference engine in pure NumPy.**

`nanoinfer` implements a modern Llama/Qwen-style decoder-only Transformer end-to-end **without PyTorch, TensorFlow, or HuggingFace `transformers`** — featuring **RMSNorm**, **Rotary Positional Embeddings (RoPE)**, **Grouped-Query Attention (GQA)**, **SwiGLU**, a pre-allocated **KV-Cache**, **per-channel INT8** and **packed group-wise INT4** weight quantization, a from-scratch **Byte-Level BPE tokenizer**, and a zero-dependency **`.safetensors`** reader/writer.

---

## Why `nanoinfer`?

Modern LLM inference frameworks hide core systems mechanics behind millions of lines of C++/CUDA glue. `nanoinfer` is built to be **readable, mathematically exact, and benchmarkable** in ~1,000 lines of strictly typed pure Python + NumPy:

- **Modern Architecture:** Pre-norm RMSNorm, RoPE, Grouped-Query Attention (supporting MHA, GQA, and MQA), and SwiGLU FFN.
- **Exact KV-Cache Engine:** Pre-allocated contiguous KV buffers turning autoregressive decode from $O(T^2)$ full recomputation into $O(T)$ incremental decoding, verified to match uncached logits within `1e-4`.
- **Real Bit-Packed Quantization:**
  - `int8`: Per-output-channel symmetric quantization (`int8` weights + `fp32` scales) for **~3.95x** linear weight compression with **0.9995** logit cosine similarity.
  - `int4`: Group-wise symmetric quantization (`group_size=32`) packing **two 4-bit weights per `uint8` byte** for **~6.40x** linear weight compression.
- **Zero-Dependency `.safetensors` Support:** Pure-Python binary parser/writer compatible with standard HuggingFace `.safetensors` headers and tensor payloads.
- **From-Scratch Byte-Level BPE Tokenizer & Sampler:** Trainable BPE merge rules, greedy/temperature/top-k/top-p (nucleus) sampling, and repetition penalty.

---

## Architecture

```mermaid
flowchart TD
    A["Input Text"] --> B["Byte-Level BPE Tokenizer"]
    B --> C["Token Embeddings"]
    C --> D["Transformer Block x N"]
    subgraph D ["Transformer Block (Llama/Qwen Style)"]
        D1["RMSNorm"] --> D2["Q, K, V Projections\n(FP32 / INT8 / Packed INT4)"]
        D2 --> D3["RoPE (start_pos)"]
        D3 --> D4["KV-Cache Update\n(Prefill O(T^2) -> Decode O(T))"]
        D4 --> D5["Grouped-Query Attention (GQA)"]
        D5 --> D6["O Projection + Residual"]
        D6 --> D7["RMSNorm -> SwiGLU FFN + Residual"]
    end
    D --> E["Final RMSNorm + LM Head"]
    E --> F["Sampler (Temp / Top-k / Top-p / Rep Penalty)"]
    F --> G["Next Token ID -> Decode Loop"]
```

---

## Benchmarks

Measured with `nanoinfer bench --preset small --format markdown` on Apple Silicon (CPU, pure NumPy, `small` preset = 3.08M parameters, 4 layers, `dim=256`, 8 query heads / 4 KV heads):

### KV-Cache Speedup (`small` — 3,082,496 params, FP32)

| Generated Tokens | Without KV-Cache (tok/s) | With KV-Cache (tok/s) | Speedup | Latency (ms/tok) | Exact Match |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | 752.6 | 2148.2 | **2.85x** | 1.33 -> 0.47 | YES |
| 64 | 600.7 | 2115.5 | **3.52x** | 1.66 -> 0.47 | YES |
| 96 | 462.1 | 2117.8 | **4.58x** | 2.16 -> 0.47 | YES |

*With KV-caching enabled, per-token decode latency stays nearly constant at **0.47 ms/tok**, whereas uncached decoding degrades linearly (`1.33 -> 1.66 -> 2.16 ms/tok`) as sequence length grows — while producing bit-identical greedy token sequences.*

### Weight Quantization (`small` — KV-Cache Enabled, 48 Decode Tokens)

| Precision | Linear Weight Memory | Compression | Decode Speed (tok/s) | Logit Cosine Sim | Logit RMSE |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `fp32` | 12032.0 KB | **1.00x** | 2191.1 | 1.000000 | 0.00000 |
| `int8` | 3048.0 KB | **3.95x** | 721.9 | 0.999546 | 0.02929 |
| `int4` | 1880.0 KB | **6.40x** | 380.8 | 0.917233 | 0.39756 |

> **Systems Note:** In pure NumPy (without fused SIMD/CUDA dequantize-GEMM kernels), `int8` and `int4` trade decode compute (on-the-fly dequantization before BLAS `sgemm`) for **3.95x–6.40x weight memory compression**. On memory-bandwidth-bound hardware with fused kernels (e.g., `llama.cpp` / CUDA), this memory reduction directly translates into faster decode throughput.

---

## Installation

```bash
git clone https://github.com/rajathgadagkar/nanoinfer.git
cd nanoinfer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

> **Requirements:** Python 3.10+, `numpy`, and `rich`.

---

## Quickstart & CLI Usage

### 1. Run the KV-Cache & Quantization Benchmarks

```bash
nanoinfer bench --preset small --format markdown
nanoinfer bench --preset tiny --format json
```

### 2. Generate Tokens with INT8 / INT4 Quantization

```bash
nanoinfer generate --prompt "Transformer inference with KV-cache" --preset small --quant int8 --max-tokens 32
```

### 3. Export & Inspect `.safetensors` Checkpoints

```bash
# Export a model preset to standard .safetensors format
nanoinfer export tiny_model.safetensors --preset tiny

# Inspect tensor names, dtypes, and shapes without loading full weights
nanoinfer inspect tiny_model.safetensors

# Load the .safetensors checkpoint and run with INT4 quantization
nanoinfer generate --checkpoint tiny_model.safetensors --quant int4 --max-tokens 24
```

---

## Python API Example

```python
from nanoinfer import (
    SamplingParams,
    TransformerModel,
    get_preset,
)
from nanoinfer.tokenizer import default_tokenizer

# Initialize a small GQA Transformer and quantize linear layers to INT8
model = TransformerModel.from_random(get_preset("small"), quant_mode="int8", seed=42)
tokenizer = default_tokenizer()

prompt_ids = tokenizer.encode("Attention with RoPE and KV-cache")
out_ids, stats = model.generate(
    prompt_ids=prompt_ids,
    max_new_tokens=32,
    sampling=SamplingParams(temperature=0.7, top_k=40, top_p=0.9, seed=42),
    use_cache=True,
)

print(f"Generated {stats.generated_tokens} tokens at {stats.tokens_per_sec:.1f} tok/s")
print(tokenizer.decode(out_ids))
```

---

## Project Structure

```text
nanoinfer/
├── .github/workflows/ci.yml           # Matrix CI (Python 3.10–3.13): ruff, mypy, pytest, bench
├── pyproject.toml                     # Packaging, ruff, mypy --strict, and pytest config
├── src/nanoinfer/
│   ├── config.py                      # ModelConfig & tiny/small/medium presets
│   ├── layers.py                      # RMSNorm, SiLU, numerically stable Softmax, RoPE
│   ├── quant.py                       # FP32Linear, per-channel Int8Linear, packed Int4Linear
│   ├── model.py                       # KVCache, TransformerBlock (GQA + SwiGLU), TransformerModel
│   ├── sampler.py                     # Greedy, temperature, top-k, top-p, repetition penalty
│   ├── tokenizer.py                   # From-scratch trainable Byte-Level BPE tokenizer
│   ├── checkpoint.py                  # Pure-Python .safetensors reader/writer & state-dict loader
│   ├── benchmark.py                   # KV-cache & quantization benchmark harness
│   └── cli.py                         # CLI entrypoint (`generate`, `bench`, `export`, `inspect`)
└── tests/                             # Unit & numerical-equivalence test suite
```

---

## Development & Quality Checks

```bash
ruff format --check src tests
ruff check src tests
mypy src/nanoinfer
pytest -v
nanoinfer bench --preset tiny --format markdown
```

---

## Roadmap

- [ ] Optional Cython / C extension for fused INT8/INT4 GEMV decode kernels
- [ ] HuggingFace Llama-3 / Qwen-2.5 weight key-mapping loader for pretrained `.safetensors`
- [ ] Speculative decoding prototype (tiny draft model + larger target verifier)
- [ ] FlashAttention-style tiled attention in NumPy for lower peak memory on long prefills

---

## License

MIT License — see [LICENSE](LICENSE) for details.
