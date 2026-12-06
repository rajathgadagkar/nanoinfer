"""Model checkpointing (.npz + config.json) and zero-dependency .safetensors reader/writer."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nanoinfer.config import ModelConfig
from nanoinfer.model import TransformerBlock, TransformerModel
from nanoinfer.quant import FloatArray, QuantMode, quantize_linear

_DTYPE_TO_SAFETENSORS: dict[str, str] = {
    "float32": "F32",
    "float16": "F16",
    "int8": "I8",
    "uint8": "U8",
    "int32": "I32",
    "int64": "I64",
}
_SAFETENSORS_TO_DTYPE: dict[str, np.dtype[Any]] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
}


def export_state_dict(model: TransformerModel) -> dict[str, FloatArray]:
    """Flatten a TransformerModel into a named dictionary of FP32 NumPy tensors."""
    tensors: dict[str, FloatArray] = {
        "tok_embeddings.weight": model.tok_embeddings.astype(np.float32, copy=False),
        "norm.weight": model.final_norm.astype(np.float32, copy=False),
        "lm_head.weight": model.lm_head.dequantize(),
    }
    for i, layer in enumerate(model.layers):
        prefix = f"layers.{i}"
        tensors[f"{prefix}.attention_norm.weight"] = layer.attn_norm.astype(np.float32, copy=False)
        tensors[f"{prefix}.attention.wq.weight"] = layer.wq.dequantize()
        tensors[f"{prefix}.attention.wk.weight"] = layer.wk.dequantize()
        tensors[f"{prefix}.attention.wv.weight"] = layer.wv.dequantize()
        tensors[f"{prefix}.attention.wo.weight"] = layer.wo.dequantize()
        tensors[f"{prefix}.ffn_norm.weight"] = layer.ffn_norm.astype(np.float32, copy=False)
        tensors[f"{prefix}.feed_forward.w_gate.weight"] = layer.w_gate.dequantize()
        tensors[f"{prefix}.feed_forward.w_up.weight"] = layer.w_up.dequantize()
        tensors[f"{prefix}.feed_forward.w_down.weight"] = layer.w_down.dequantize()
    return tensors


def load_from_state_dict(
    config: ModelConfig,
    tensors: dict[str, NDArray[Any]],
    quant_mode: QuantMode = "fp32",
) -> TransformerModel:
    """Construct a TransformerModel from a named state dict with optional quantization."""
    layers: list[TransformerBlock] = []
    for i in range(config.n_layers):
        prefix = f"layers.{i}"
        layers.append(
            TransformerBlock(
                attn_norm=np.asarray(tensors[f"{prefix}.attention_norm.weight"], dtype=np.float32),
                wq=quantize_linear(
                    np.asarray(tensors[f"{prefix}.attention.wq.weight"], dtype=np.float32),
                    quant_mode,
                ),
                wk=quantize_linear(
                    np.asarray(tensors[f"{prefix}.attention.wk.weight"], dtype=np.float32),
                    quant_mode,
                ),
                wv=quantize_linear(
                    np.asarray(tensors[f"{prefix}.attention.wv.weight"], dtype=np.float32),
                    quant_mode,
                ),
                wo=quantize_linear(
                    np.asarray(tensors[f"{prefix}.attention.wo.weight"], dtype=np.float32),
                    quant_mode,
                ),
                ffn_norm=np.asarray(tensors[f"{prefix}.ffn_norm.weight"], dtype=np.float32),
                w_gate=quantize_linear(
                    np.asarray(tensors[f"{prefix}.feed_forward.w_gate.weight"], dtype=np.float32),
                    quant_mode,
                ),
                w_up=quantize_linear(
                    np.asarray(tensors[f"{prefix}.feed_forward.w_up.weight"], dtype=np.float32),
                    quant_mode,
                ),
                w_down=quantize_linear(
                    np.asarray(tensors[f"{prefix}.feed_forward.w_down.weight"], dtype=np.float32),
                    quant_mode,
                ),
            )
        )

    tok_emb = np.asarray(tensors["tok_embeddings.weight"], dtype=np.float32)
    final_norm = np.asarray(tensors["norm.weight"], dtype=np.float32)
    lm_head_w = np.asarray(tensors.get("lm_head.weight", tok_emb), dtype=np.float32)

    return TransformerModel(
        config=config,
        tok_embeddings=tok_emb,
        layers=layers,
        final_norm=final_norm,
        lm_head=quantize_linear(lm_head_w, quant_mode),
        quant_mode=quant_mode,
    )


def save_safetensors(
    path: Path,
    tensors: dict[str, NDArray[Any]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write NumPy arrays to the standard HuggingFace .safetensors binary format."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata

    chunks: list[bytes] = []
    offset = 0
    for name, arr in sorted(tensors.items()):
        contig = np.ascontiguousarray(arr)
        st_dtype = _DTYPE_TO_SAFETENSORS.get(contig.dtype.name)
        if st_dtype is None:
            raise ValueError(f"Unsupported dtype {contig.dtype} for safetensors export.")
        raw = contig.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(contig.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def inspect_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the JSON header of a .safetensors file without loading tensor payloads."""
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header_bytes = f.read(header_len)
    parsed = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Invalid safetensors header.")
    return parsed


def load_safetensors(path: Path) -> tuple[dict[str, NDArray[Any]], dict[str, str]]:
    """Load tensors and optional metadata from a .safetensors file into NumPy arrays."""
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        payload = f.read()

    metadata = dict(header.pop("__metadata__", {}))
    tensors: dict[str, NDArray[Any]] = {}
    for name, info in header.items():
        dtype = _SAFETENSORS_TO_DTYPE.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported safetensors dtype {info['dtype']!r} in tensor {name!r}.")
        start, end = info["data_offsets"]
        arr = np.frombuffer(
            payload, dtype=dtype, count=(end - start) // dtype.itemsize, offset=start
        )
        tensors[name] = arr.reshape(info["shape"]).copy()

    _ = data_start
    return tensors, metadata


def save_model_safetensors(model: TransformerModel, path: Path) -> None:
    """Save a TransformerModel and its ModelConfig into a single .safetensors file."""
    tensors = export_state_dict(model)
    metadata = {"nanoinfer_config": json.dumps(model.config.to_dict())}
    save_safetensors(path, tensors, metadata=metadata)


def load_model_safetensors(path: Path, quant_mode: QuantMode = "fp32") -> TransformerModel:
    """Load a TransformerModel from a .safetensors file saved by `save_model_safetensors`."""
    tensors, metadata = load_safetensors(path)
    if "nanoinfer_config" not in metadata:
        raise ValueError("Missing 'nanoinfer_config' metadata in safetensors file.")
    config = ModelConfig.from_dict(json.loads(metadata["nanoinfer_config"]))
    return load_from_state_dict(config, tensors, quant_mode=quant_mode)
