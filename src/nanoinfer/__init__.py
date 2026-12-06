"""nanoinfer: Minimal from-scratch Transformer inference engine in pure NumPy."""

from nanoinfer.config import ModelConfig, get_preset
from nanoinfer.model import KVCache, TransformerModel
from nanoinfer.quant import QuantMode
from nanoinfer.sampler import SamplingParams, sample_next_token
from nanoinfer.tokenizer import BPETokenizer

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BPETokenizer",
    "KVCache",
    "ModelConfig",
    "QuantMode",
    "SamplingParams",
    "TransformerModel",
    "get_preset",
    "sample_next_token",
]
