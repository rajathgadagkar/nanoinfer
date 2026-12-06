"""Tests for .safetensors serialization and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nanoinfer.checkpoint import (
    inspect_safetensors_header,
    load_model_safetensors,
    save_model_safetensors,
)
from nanoinfer.cli import main
from nanoinfer.config import get_preset
from nanoinfer.model import TransformerModel


def test_safetensors_roundtrip_exact_logits(tmp_path: Path) -> None:
    model = TransformerModel.from_random(get_preset("tiny"), quant_mode="fp32", seed=11)
    ckpt = tmp_path / "tiny.safetensors"
    save_model_safetensors(model, ckpt)

    header = inspect_safetensors_header(ckpt)
    assert "tok_embeddings.weight" in header
    assert "layers.0.attention.wq.weight" in header

    reloaded = load_model_safetensors(ckpt, quant_mode="fp32")
    prompt = [3, 14, 15, 92]
    assert np.allclose(model.forward(prompt), reloaded.forward(prompt), atol=1e-6)


def test_cli_export_inspect_generate_and_bench(tmp_path: Path, capsys: object) -> None:
    ckpt = tmp_path / "model.safetensors"
    assert main(["export", str(ckpt), "--preset", "tiny"]) == 0
    assert ckpt.exists()

    assert main(["inspect", str(ckpt)]) == 0
    assert (
        main(["generate", "--checkpoint", str(ckpt), "--quant", "int8", "--max-tokens", "8"]) == 0
    )
    _ = capsys.readouterr()  # type: ignore[attr-defined]

    assert main(["bench", "--preset", "tiny", "--format", "json"]) == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert payload["preset"] == "tiny"
    assert all(row["exact_match"] is True for row in payload["kv_cache_results"])
    assert len(payload["quant_results"]) == 3
