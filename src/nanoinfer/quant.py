"""Weight quantization primitives: FP32, per-channel INT8, and packed group-wise INT4."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
QuantMode = Literal["fp32", "int8", "int4"]


class LinearLayer(ABC):
    """Base interface for quantized or full-precision linear projections `y = x @ W^T`."""

    out_features: int
    in_features: int
    mode: QuantMode

    @abstractmethod
    def forward(self, x: FloatArray) -> FloatArray:
        """Apply linear projection to input tensor of shape (..., in_features)."""

    @abstractmethod
    def dequantize(self) -> FloatArray:
        """Reconstruct FP32 weight matrix of shape (out_features, in_features)."""

    @property
    @abstractmethod
    def nbytes(self) -> int:
        """Total memory footprint of stored weights and quantization scales in bytes."""


class FP32Linear(LinearLayer):
    """Standard 32-bit floating point linear layer."""

    mode: QuantMode = "fp32"

    def __init__(self, weight: FloatArray) -> None:
        self.weight: FloatArray = np.ascontiguousarray(weight, dtype=np.float32)
        self.out_features, self.in_features = self.weight.shape

    def forward(self, x: FloatArray) -> FloatArray:
        return np.asarray(x @ self.weight.T, dtype=np.float32)

    def dequantize(self) -> FloatArray:
        return np.asarray(self.weight.copy(), dtype=np.float32)

    @property
    def nbytes(self) -> int:
        return int(self.weight.nbytes)


class Int8Linear(LinearLayer):
    """Per-output-channel symmetric INT8 quantized linear layer (~4x memory reduction)."""

    mode: QuantMode = "int8"

    def __init__(self, weight: FloatArray) -> None:
        w = np.asarray(weight, dtype=np.float32)
        self.out_features, self.in_features = w.shape
        # Per-channel max absolute value
        max_abs = np.max(np.abs(w), axis=1, keepdims=True)
        scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(w / scales), -127, 127).astype(np.int8)
        self.qweight: NDArray[np.int8] = np.ascontiguousarray(q)
        self.scales: FloatArray = np.ascontiguousarray(scales.reshape(-1))

    def dequantize(self) -> FloatArray:
        return np.asarray(self.qweight.astype(np.float32) * self.scales[:, None], dtype=np.float32)

    def forward(self, x: FloatArray) -> FloatArray:
        # Compute x @ qweight.T in float32 then apply per-channel scale
        out = x @ self.qweight.astype(np.float32).T
        return np.asarray(out * self.scales, dtype=np.float32)

    @property
    def nbytes(self) -> int:
        return int(self.qweight.nbytes + self.scales.nbytes)


class Int4Linear(LinearLayer):
    """Group-wise symmetric INT4 linear layer packing two 4-bit weights per uint8 byte (~7x savings)."""

    mode: QuantMode = "int4"

    def __init__(self, weight: FloatArray, group_size: int = 32) -> None:
        w = np.asarray(weight, dtype=np.float32)
        self.out_features, self.in_features = w.shape
        if self.in_features % group_size != 0:
            raise ValueError(
                f"in_features ({self.in_features}) must be divisible by group_size ({group_size})."
            )
        if group_size % 2 != 0:
            raise ValueError("group_size must be even for 2-per-byte nibble packing.")

        self.group_size = group_size
        n_groups = self.in_features // group_size
        grouped = w.reshape(self.out_features, n_groups, group_size)

        # Symmetric signed 4-bit range [-7, 7], stored as unsigned offset [0, 14] via +8
        max_abs = np.max(np.abs(grouped), axis=2, keepdims=True)
        scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
        q_signed = np.clip(np.round(grouped / scales), -7, 7).astype(np.int16)
        q_unsigned = (q_signed + 8).astype(np.uint8).reshape(self.out_features, self.in_features)

        # Pack pairs of 4-bit values: low nibble = even col, high nibble = odd col
        low = q_unsigned[:, 0::2]
        high = q_unsigned[:, 1::2]
        packed = (low | (high << 4)).astype(np.uint8)

        self.packed_weight: NDArray[np.uint8] = np.ascontiguousarray(packed)
        self.scales: FloatArray = np.ascontiguousarray(scales.reshape(self.out_features, n_groups))

    def dequantize(self) -> FloatArray:
        low = (self.packed_weight & np.uint8(0x0F)).astype(np.int16) - 8
        high = ((self.packed_weight >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int16) - 8

        unpacked = np.empty((self.out_features, self.in_features), dtype=np.float32)
        unpacked[:, 0::2] = low
        unpacked[:, 1::2] = high

        n_groups = self.in_features // self.group_size
        deq = (
            unpacked.reshape(self.out_features, n_groups, self.group_size) * self.scales[:, :, None]
        )
        return np.asarray(deq.reshape(self.out_features, self.in_features), dtype=np.float32)

    def forward(self, x: FloatArray) -> FloatArray:
        w = self.dequantize()
        return np.asarray(x @ w.T, dtype=np.float32)

    @property
    def nbytes(self) -> int:
        return int(self.packed_weight.nbytes + self.scales.nbytes)


def quantize_linear(
    weight: FloatArray, mode: QuantMode = "fp32", group_size: int = 32
) -> LinearLayer:
    """Wrap an FP32 weight matrix into the requested LinearLayer quantization mode."""
    if mode == "fp32":
        return FP32Linear(weight)
    if mode == "int8":
        return Int8Linear(weight)
    if mode == "int4":
        return Int4Linear(weight, group_size=group_size)
    raise ValueError(f"Unsupported quantization mode: {mode!r}")
