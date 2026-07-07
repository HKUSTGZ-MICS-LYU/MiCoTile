"""Shared quantization utilities for MiCoTile kernels.

Adapted from ``ref/TileKernels/tile_kernels/quant/common.py`` and
``ref/TileOPs/tileops/kernels/`` patterns.

Provides:
- ``QuantTensor`` type alias for (data, scale) tuples.
- SM-aware vectorized load/store width.
- Structured config dataclasses for quantized operations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

#: A quantized tensor: ``(data, scale)`` where *data* is int8 (possibly
#: packed) and *scale* is a float32 scalar or per-channel/group tensor.
QuantTensor = Tuple[torch.Tensor, torch.Tensor]

# ---------------------------------------------------------------------------
# Vectorization helpers
# ---------------------------------------------------------------------------


def get_best_vectorize_size(dtype: torch.dtype | None = None) -> int:
    """Return the optimal vectorized load/store width in bytes.

    On SM >= 80 (Ampere+), 128-bit (16-byte) loads are optimal.
    On older GPUs, 64-bit (8-byte) is the maximum coalesced width.

    When *dtype* is provided, returns the number of *elements* per
    vectorized transaction rather than bytes.
    """
    if torch.cuda.is_available():
        major = torch.cuda.get_device_capability(0)[0]
        width_bits = 128 if major >= 8 else 64
    else:
        width_bits = 128  # default for modern hardware

    if dtype is not None:
        return width_bits // (dtype.itemsize * 8)
    return width_bits // 8  # bytes


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantConfig:
    """Configuration for a weight-only quantization operation.

    Attributes:
        bitwidth: Number of bits per weight element (1-8).
        group_size: Number of elements sharing one scale factor.
            Use -1 for per-tensor quantization.
        symmetric: Whether zero-point is at 0 (True) or stored (False).
        storage_dtype: Torch dtype used for packed storage (int8 default).
    """
    bitwidth: int
    group_size: int = -1
    symmetric: bool = True
    storage_dtype: torch.dtype = torch.int8

    @property
    def pack_factor(self) -> int:
        """Number of logical elements packed per storage element."""
        if self.bitwidth >= 8:
            return 1
        return 8 // self.bitwidth

    @property
    def num_groups(self, K: int) -> int:
        """Number of scale-factor groups for input dimension *K*."""
        if self.group_size <= 0:
            return 1
        return (K + self.group_size - 1) // self.group_size


@dataclass(frozen=True)
class DequantConfig:
    """Configuration for a dequantize-then-compute operation.

    Attributes:
        input_dtype: Activation data type (fp16, bf16, int8).
        output_dtype: Output data type (usually same as input).
        accum_dtype: Accumulator type (float32, int32 for dp4a).
        use_fast_decoding: Whether to use LOP3-based fast unpacking.
    """
    input_dtype: torch.dtype = torch.float16
    output_dtype: torch.dtype = torch.float16
    accum_dtype: torch.dtype = torch.float32
    use_fast_decoding: bool = False


# ---------------------------------------------------------------------------
# Shared-memory sizing helper
# ---------------------------------------------------------------------------


def shared_memory_bytes(*arrays: tuple) -> int:
    """Estimate shared memory usage for a set of tile allocations.

    Each element of *arrays* is ``(shape_tuple, dtype)``.

    Example::

        >>> shared_memory_bytes(((64, 128), torch.float16), ((32, 64), torch.int8))
        9216  # bytes
    """
    total = 0
    for shape, dtype in arrays:
        nelem = 1
        for s in shape:
            nelem *= s
        total += nelem * dtype.itemsize
    return total


def get_shared_memory_limit_bytes() -> int:
    """Return shared memory per block (bytes) for the current GPU."""
    if not torch.cuda.is_available():
        return 49152
    props = torch.cuda.get_device_properties(0)
    return props.shared_memory_per_block_optin  # maximum configurable
