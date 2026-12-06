"""Model architecture configuration and built-in presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a modern Llama/Qwen-style decoder-only Transformer."""

    vocab_size: int = 512
    dim: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 4
    hidden_dim: int = 704
    max_seq_len: int = 512
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads}).")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")
        if self.dim % 32 != 0 or self.hidden_dim % 32 != 0:
            raise ValueError(
                "dim and hidden_dim must be multiples of 32 for INT4 group quantization."
            )

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def kv_repeats(self) -> int:
        return self.n_heads // self.n_kv_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(**data)


PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(
        vocab_size=512,
        dim=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=352,
        max_seq_len=512,
    ),
    "small": ModelConfig(
        vocab_size=512,
        dim=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=4,
        hidden_dim=704,
        max_seq_len=512,
    ),
    "medium": ModelConfig(
        vocab_size=1024,
        dim=512,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        hidden_dim=1408,
        max_seq_len=512,
    ),
}


def get_preset(name: str) -> ModelConfig:
    key = name.lower().strip()
    if key not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(sorted(PRESETS))}.")
    return PRESETS[key]
