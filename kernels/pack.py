"""Weight packing utilities for MiCoTile.

At init time, quantized weights (int8 with values in [-2^(bit-1), 2^(bit-1)-1])
are packed into compact int8 storage to reduce GPU memory bandwidth:

  - 8-bit → no packing (already int8)
  - 4-bit → 2 values per int8 byte (K dimension halved)
  - 2-bit → 4 values per int8 byte (K dimension quartered)
  - 1-bit → 8 values per int8 byte (K dimension divided by 8)

At inference time, the fused TileLang kernel unpacks inline and dequantizes
before the GEMM.
"""

import torch

__all__ = ["pack_weights", "get_pack_factor"]


def get_pack_factor(w_bit: int) -> int:
    """Number of logical elements packed into one int8 byte."""
    if w_bit >= 8:
        return 1
    elif w_bit >= 4:
        return 2
    elif w_bit >= 2:
        return 4
    elif w_bit >= 1:
        return 8
    else:
        raise ValueError(f"Unsupported bitwidth: {w_bit}")


def pack_weights(qw: torch.Tensor, w_bit: int) -> tuple[torch.Tensor, int]:
    """Pack quantized weights for compact GPU storage.

    The returned tensor is **transposed** to ``[K // pf, N]`` layout so that
    the TileLang GEMM can load tiles with the contraction dimension (K)
    contiguous.

    Args:
        qw: Quantized weight tensor ``[N, K]``.  MiCo's ``weight_quant``
            returns float32, but values are integer-rounded.  We cast to
            int8 after clamping.
        w_bit: Bitwidth (1, 2, 4, or 8).

    Returns:
        ``(packed_tensor, pack_factor)`` where *packed_tensor* has shape
        ``[K // pack_factor, N]`` (transposed for GEMM) and *pack_factor*
        is 1, 2, 4, or 8.
    """
    # MiCo's weight_quant returns float32. Convert to int8.
    qw = qw.round().to(torch.int8)

    if w_bit >= 8:
        return qw.T.contiguous().to(torch.int8), 1

    N, K = qw.shape
    pf = get_pack_factor(w_bit)
    if K % pf != 0:
        raise ValueError(
            f"K={K} must be divisible by {pf} for {w_bit}-bit packing. "
            f"Pad the weight before calling pack_weights."
        )

    if w_bit == 4:
        # Pack two 4-bit signed values into one int8 along dim-1.
        qw_4 = qw.reshape(N, K // 2, 2)
        lo = qw_4[..., 0] & 0xF
        hi = qw_4[..., 1] & 0xF
        packed = (hi << 4) | lo  # [N, K//2]
        return packed.T.contiguous().to(torch.int8), pf  # → [K//2, N]

    elif w_bit == 2:
        qw_2 = qw.reshape(N, K // 4, 4)
        packed = (
            ((qw_2[..., 0] & 0x3) << 0) |
            ((qw_2[..., 1] & 0x3) << 2) |
            ((qw_2[..., 2] & 0x3) << 4) |
            ((qw_2[..., 3] & 0x3) << 6)
        )
        return packed.T.contiguous().to(torch.int8), pf  # → [K//4, N]

    elif w_bit == 1:
        qw_1 = qw.reshape(N, K // 8, 8)
        bits = (qw_1 > 0).to(torch.int8)
        packed = (
            (bits[..., 0] << 0) |
            (bits[..., 1] << 1) |
            (bits[..., 2] << 2) |
            (bits[..., 3] << 3) |
            (bits[..., 4] << 4) |
            (bits[..., 5] << 5) |
            (bits[..., 6] << 6) |
            (bits[..., 7] << 7)
        )
        return packed.T.contiguous().to(torch.int8), pf  # → [K//8, N]

    else:
        raise ValueError(f"Unsupported bitwidth: {w_bit}")


def unpack_4bit(packed: torch.Tensor) -> torch.Tensor:
    """Unpack 4-bit weights back to int8 (for testing / reference).

    Args:
        packed: ``[N, K//2]`` int8 tensor.

    Returns:
        ``[N, K]`` int8 tensor with sign-extended values.
    """
    N, K_half = packed.shape
    flat = torch.empty(N, K_half * 2, dtype=torch.int8, device=packed.device)
    # Low nibble: sign-extend via (x << 4) >> 4
    lo = (packed << 4) >> 4  # arithmetic shift
    hi = packed >> 4
    flat[:, 0::2] = lo
    flat[:, 1::2] = hi
    return flat
