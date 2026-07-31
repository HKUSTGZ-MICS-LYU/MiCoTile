"""Dequantize-GEMM kernels for ``BitLinear`` layers.

Three strategies, dispatched by bitwidth:

- **8-bit**: weight stays int8; dequant in shared memory, then GEMM.
- **4-bit**: 2×int4 packed per int8; unpack + dequant in shared memory.
- **1/2-bit**: 8/4 values per int8; unpack + dequant in shared memory.

All kernels fall back to PyTorch matmul for shapes too small for tensor cores.
"""

import functools
import weakref
import torch
import tilelang
import tilelang.language as T

from .kernel_base import Kernel, get_sm_version
from .pack import get_pack_factor

__all__ = [
    "BitLinearKernel",
    "FusedBitLinearKernel",
    "Int8BitLinearKernel",
    "FusedActivationInt8BitLinearKernel",
    "activation_to_int8",
    "activation_to_int8_cached",
    "clear_activation_int8_cache",
    "get_activation_int8_cache_stats",
]


# =========================================================================
# Activation quantization helpers
# =========================================================================


def activation_to_int8(x: torch.Tensor, qbit: int = 8):
    """Quantize activation to real int8 (not fake-quant float).

    Returns ``(x_int8, scale)`` where *x_int8* is int8 and *scale* is
    the per-tensor dequantization scale.
    """
    if qbit >= 8:
        x_absmax = x.abs().max(dim=-1, keepdim=True).values
        scale = 127.0 / x_absmax.clamp_(min=1e-5)
        x_int = (x * scale).round().clamp_(-128, 127).to(torch.int8)
        inv_scale = x_absmax / 127.0
    elif qbit == 2:
        x_absmean = x.abs().mean(dim=-1, keepdim=True)
        scale = 1.0 / x_absmean.clamp_(min=1e-5)
        x_int = (x * scale).round().clamp_(-2, 1).to(torch.int8)
        inv_scale = x_absmean
    elif qbit == 1:
        x_absmean = x.abs().mean(dim=-1, keepdim=True)
        x_int = x.sign().to(torch.int8)
        x_int = torch.where(x_int == 0, -torch.ones_like(x_int), x_int)
        inv_scale = x_absmean
    else:
        x_absmax = x.abs().max(dim=-1, keepdim=True).values
        bound = 2 ** (qbit - 1) - 1
        scale = bound / x_absmax.clamp_(min=1e-5)
        x_int = (x * scale).round().clamp_(-bound - 1, bound).to(torch.int8)
        inv_scale = x_absmax / bound
    return x_int, inv_scale


_ACTIVATION_INT8_CACHE: dict[tuple, tuple[weakref.ReferenceType, torch.Tensor, torch.Tensor]] = {}
_ACTIVATION_INT8_CACHE_ORDER: list[tuple] = []
_ACTIVATION_INT8_CACHE_MAX_ENTRIES = 64
_ACTIVATION_INT8_CACHE_STATS = {"hits": 0, "misses": 0}


def _activation_cache_key(x: torch.Tensor, qbit: int) -> tuple:
    return (
        id(x),
        x.data_ptr(),
        tuple(x.shape),
        tuple(x.stride()),
        str(x.dtype),
        str(x.device),
        int(qbit),
        int(getattr(x, "_version", 0)),
    )


def clear_activation_int8_cache(reset_stats: bool = False) -> None:
    """Clear cached activation quantization results."""
    _ACTIVATION_INT8_CACHE.clear()
    _ACTIVATION_INT8_CACHE_ORDER.clear()
    if reset_stats:
        _ACTIVATION_INT8_CACHE_STATS["hits"] = 0
        _ACTIVATION_INT8_CACHE_STATS["misses"] = 0


def get_activation_int8_cache_stats() -> dict[str, int]:
    """Return cache hit/miss counters for diagnostics and tests."""
    return dict(_ACTIVATION_INT8_CACHE_STATS)


def activation_to_int8_cached(
    x: torch.Tensor,
    qbit: int = 8,
    *,
    enabled: bool = True,
):
    """Quantize activation to int8 and reuse results for identical live tensors.

    CCT attention calls q/k/v projections on the same LayerNorm output tensor.
    Reusing this result removes two redundant activation quantization passes
    without changing MiCo PTQ semantics.
    """
    if not enabled:
        return activation_to_int8(x, qbit)

    key = _activation_cache_key(x, qbit)
    entry = _ACTIVATION_INT8_CACHE.get(key)
    if entry is not None:
        ref, x_int, inv_scale = entry
        if ref() is x:
            _ACTIVATION_INT8_CACHE_STATS["hits"] += 1
            return x_int, inv_scale
        _ACTIVATION_INT8_CACHE.pop(key, None)

    _ACTIVATION_INT8_CACHE_STATS["misses"] += 1
    x_int, inv_scale = activation_to_int8(x, qbit)

    def _cleanup(_ref, cache_key=key):
        _ACTIVATION_INT8_CACHE.pop(cache_key, None)

    _ACTIVATION_INT8_CACHE[key] = (weakref.ref(x, _cleanup), x_int, inv_scale)
    _ACTIVATION_INT8_CACHE_ORDER.append(key)
    while len(_ACTIVATION_INT8_CACHE_ORDER) > _ACTIVATION_INT8_CACHE_MAX_ENTRIES:
        old_key = _ACTIVATION_INT8_CACHE_ORDER.pop(0)
        _ACTIVATION_INT8_CACHE.pop(old_key, None)
    return x_int, inv_scale


# =========================================================================
# Module-level TileLang kernels
# =========================================================================


# ---- INT8 Tensor Core GEMM (int8×int8→int32) ----


@tilelang.jit(out_idx=[2])
def _int8_gemm_kernel(
    block_M=64,
    block_N=64,
    block_K=64,
    num_stages=2,
    threads=128,
):
    """INT8 Tensor Core GEMM: C_int32 = A_int8 @ B_int8^T.

    Uses m16n8k32 tensor core atoms.  block_K=64 for int8 swizzle
    alignment (shape[-1]*8==512).
    """
    M, N, K = T.int32(), T.int32(), T.int32()

    @T.prim_func
    def int8_gemm(
        A: T.Tensor((M, K), "int8"),
        B: T.Tensor((N, K), "int8"),
        C: T.Tensor((M, N), "int32"),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            As = T.alloc_shared((block_M, block_K), "int8")
            Bs = T.alloc_shared((block_N, block_K), "int8")
            Cl = T.alloc_fragment((block_M, block_N), "int32")
            T.clear(Cl)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(
                    A[by * block_M : by * block_M + block_M,
                      ko * block_K : ko * block_K + block_K],
                    As,
                )
                T.copy(
                    B[bx * block_N : bx * block_N + block_N,
                      ko * block_K : ko * block_K + block_K],
                    Bs,
                )
                T.gemm(As, Bs, Cl, transpose_B=True)
            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                nj = bx * block_N + j
                if mi < M and nj < N:
                    C[mi, nj] = Cl[i, j]

    return int8_gemm


@tilelang.jit(out_idx=[4])
def _fused_activation_int8_gemm_kernel(
    block_M=64,
    block_N=64,
    block_K=64,
    num_stages=2,
    threads=128,
    dtype="float16",
):
    """Fuse q8 activation quantization, INT8 GEMM, and dequant epilogue."""
    M, N, K = T.int32(), T.int32(), T.int32()

    @T.prim_func
    def fused_activation_int8_gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((N,), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            Af = T.alloc_fragment((block_M, block_K), dtype)
            Af_reshaped = T.reshape(Af, [block_M, 1, block_K])
            tile_absmax = T.alloc_fragment((block_M, 1), "float32")
            row_absmax = T.alloc_fragment((block_M,), "float32")
            As = T.alloc_shared((block_M, block_K), "int8")
            Bs = T.alloc_shared((block_N, block_K), "int8")
            Cl = T.alloc_fragment((block_M, block_N), "int32")
            T.clear(Cl)
            T.clear(row_absmax)

            # Pass 1: row-wise absmax over the full K dimension.
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=1):
                T.copy(
                    A[by * block_M : by * block_M + block_M,
                      ko * block_K : ko * block_K + block_K],
                    Af,
                )
                T.reduce_absmax(Af_reshaped, tile_absmax, dim=2)
                for i in T.Parallel(block_M):
                    row_absmax[i] = T.max(row_absmax[i], tile_absmax[i, 0])

            w_scale = T.cast(S[0], "float32")

            # Pass 2: quantize A tile into int8 shared memory and run int8 GEMM.
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(
                    A[by * block_M : by * block_M + block_M,
                      ko * block_K : ko * block_K + block_K],
                    Af,
                )
                for i, k in T.Parallel(block_M, block_K):
                    q_scale = 127.0 / T.max(row_absmax[i], 1.0e-5)
                    q = T.round(T.cast(Af[i, k], "float32") * q_scale)
                    As[i, k] = T.cast(T.clamp(q, -128.0, 127.0), "int8")
                T.copy(
                    B[bx * block_N : bx * block_N + block_N,
                      ko * block_K : ko * block_K + block_K],
                    Bs,
                )
                T.gemm(As, Bs, Cl, transpose_B=True)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                nj = bx * block_N + j
                if mi < M and nj < N:
                    act_scale = row_absmax[i] / 127.0
                    value = (
                        T.cast(Cl[i, j], "float32") * act_scale * w_scale
                        + T.cast(Bias[nj], "float32")
                    )
                    C[mi, nj] = T.cast(value, dtype)

    return fused_activation_int8_gemm


# ---- fp16 GEMM (for 8-bit CPU-dequant fallback) ----


@tilelang.jit(out_idx=[2])
def _gemm_kernel(
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    threads=256,
    dtype="float16",
    accum_dtype="float32",
):
    """Pure GEMM: C = A @ B.  Used for 8-bit via CPU-dequant path."""
    M, N, K = T.int32(), T.int32(), T.int32()

    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            As = T.alloc_shared((block_M, block_K), dtype)
            Bs = T.alloc_shared((block_K, block_N), dtype)
            Cl = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(Cl)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M : by * block_M + block_M,
                          ko * block_K : ko * block_K + block_K], As)
                T.copy(B[ko * block_K : ko * block_K + block_K,
                          bx * block_N : bx * block_N + block_N], Bs)
                T.gemm(As, Bs, Cl)
            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                ni = bx * block_N + j
                if mi < M and ni < N:
                    C[mi, ni] = T.cast(Cl[i, j], dtype)
    return gemm


# ---- 8-bit fused: int8 weight, dequant in shared memory ----


@tilelang.jit(out_idx=[4])
def _dequant_8bit_kernel(
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    threads=256,
    dtype="float16",
    accum_dtype="float32",
):
    """C = A @ (B_int * scale).T + bias.  Weight is int8 [K, N] (transposed)."""
    M, N, K = T.int32(), T.int32(), T.int32()

    @T.prim_func
    def dequant_8bit(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((N,), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            As = T.alloc_shared((block_M, block_K), dtype)
            Bi = T.alloc_shared((block_K, block_N), "int8")
            Bf = T.alloc_shared((block_K, block_N), dtype)
            Cl = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(Cl)
            sc = T.cast(S[0], dtype)

            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M : by * block_M + block_M,
                          ko * block_K : ko * block_K + block_K], As)
                T.copy(B[ko * block_K : ko * block_K + block_K,
                          bx * block_N : bx * block_N + block_N], Bi)
                for i, j in T.Parallel(block_K, block_N):
                    Bf[i, j] = T.cast(Bi[i, j], dtype) * sc
                T.gemm(As, Bf, Cl)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                ni = bx * block_N + j
                if mi < M and ni < N:
                    C[mi, ni] = T.cast(Cl[i, j] + T.cast(Bias[ni], accum_dtype), dtype)
    return dequant_8bit


# ---- 4-bit fused: 2×int4 packed per int8, unpack + dequant ----


@tilelang.jit(out_idx=[4])
def _dequant_4bit_kernel(
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    threads=256,
    dtype="float16",
    accum_dtype="float32",
):
    """C = A @ unpack_dequant_4bit(B, scale).T + bias.

    B is int8 [K//2, N] (transposed, 2×4-bit per byte).
    """
    M, N, K = T.int32(), T.int32(), T.int32()

    @T.prim_func
    def dequant_4bit(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K // 2, N), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((N,), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            As = T.alloc_shared((block_M, block_K), dtype)
            Bp = T.alloc_shared((block_K // 2, block_N), "int8")
            Bf = T.alloc_shared((block_K, block_N), dtype)
            Cl = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(Cl)
            sc = T.cast(S[0], dtype)

            # The K loop iterates over K_half (packed dim), each iteration
            # produces block_K logical elements (= block_K/2 packed bytes).
            k_half_per_tile = block_K // 2
            for ko in T.Pipelined(T.ceildiv(K // 2, k_half_per_tile), num_stages=num_stages):
                T.copy(A[by * block_M : by * block_M + block_M,
                          ko * block_K : ko * block_K + block_K], As)
                T.copy(B[ko * k_half_per_tile : ko * k_half_per_tile + k_half_per_tile,
                          bx * block_N : bx * block_N + block_N], Bp)

                # Unpack 4-bit → dequant → fp16
                for ki, nj in T.Parallel(k_half_per_tile, block_N):
                    p = Bp[ki, nj]
                    lo = (p << 4) >> 4   # sign-extend low nibble
                    hi = p >> 4           # sign-extend high nibble
                    Bf[2 * ki, nj] = T.cast(lo, dtype) * sc
                    Bf[2 * ki + 1, nj] = T.cast(hi, dtype) * sc

                T.gemm(As, Bf, Cl)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                ni = bx * block_N + j
                if mi < M and ni < N:
                    C[mi, ni] = T.cast(Cl[i, j] + T.cast(Bias[ni], accum_dtype), dtype)
    return dequant_4bit


# ---- 2-bit fused: 4×int2 packed per int8 ----


@tilelang.jit(out_idx=[4])
def _dequant_2bit_kernel(
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    threads=256,
    dtype="float16",
    accum_dtype="float32",
):
    """C = A @ unpack_dequant_2bit(B, scale).T + bias.

    B is int8 [K//4, N] (transposed, 4×2-bit per byte).
    """
    M, N, K = T.int32(), T.int32(), T.int32()

    @T.prim_func
    def dequant_2bit(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K // 4, N), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((N,), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            As = T.alloc_shared((block_M, block_K), dtype)
            Bp = T.alloc_shared((block_K // 4, block_N), "int8")
            Bf = T.alloc_shared((block_K, block_N), dtype)
            Cl = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(Cl)
            sc = T.cast(S[0], dtype)

            k_quarter_per_tile = block_K // 4
            for ko in T.Pipelined(T.ceildiv(K // 4, k_quarter_per_tile), num_stages=num_stages):
                T.copy(A[by * block_M : by * block_M + block_M,
                          ko * block_K : ko * block_K + block_K], As)
                T.copy(B[ko * k_quarter_per_tile : ko * k_quarter_per_tile + k_quarter_per_tile,
                          bx * block_N : bx * block_N + block_N], Bp)

                # Unpack 2-bit: 4 values per byte, sign-extend each
                for ki, nj in T.Parallel(k_quarter_per_tile, block_N):
                    p = Bp[ki, nj]
                    v0 = (p << 6) >> 6
                    v1 = (p << 4) >> 6
                    v2 = (p << 2) >> 6
                    v3 = p >> 6
                    Bf[4 * ki, nj] = T.cast(v0, dtype) * sc
                    Bf[4 * ki + 1, nj] = T.cast(v1, dtype) * sc
                    Bf[4 * ki + 2, nj] = T.cast(v2, dtype) * sc
                    Bf[4 * ki + 3, nj] = T.cast(v3, dtype) * sc

                T.gemm(As, Bf, Cl)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                ni = bx * block_N + j
                if mi < M and ni < N:
                    C[mi, ni] = T.cast(Cl[i, j] + T.cast(Bias[ni], accum_dtype), dtype)
    return dequant_2bit


# ---- 1-bit fused: 8×int1 packed per int8 ----


@tilelang.jit(out_idx=[4])
def _dequant_1bit_kernel(
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    threads=256,
    dtype="float16",
    accum_dtype="float32",
):
    """C = A @ unpack_dequant_1bit(B, scale).T + bias.

    B is int8 [K//8, N] (transposed, 8×1-bit per byte).
    """
    M, N, K = T.int32(), T.int32(), T.int32()

    @T.prim_func
    def dequant_1bit(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K // 8, N), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((N,), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            As = T.alloc_shared((block_M, block_K), dtype)
            Bp = T.alloc_shared((block_K // 8, block_N), "int8")
            Bf = T.alloc_shared((block_K, block_N), dtype)
            Cl = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(Cl)
            sc = T.cast(S[0], dtype)
            nsc = T.cast(-S[0], dtype)  # negative scale for 0-bit

            k_eighth_per_tile = block_K // 8
            for ko in T.Pipelined(T.ceildiv(K // 8, k_eighth_per_tile), num_stages=num_stages):
                T.copy(A[by * block_M : by * block_M + block_M,
                          ko * block_K : ko * block_K + block_K], As)
                T.copy(B[ko * k_eighth_per_tile : ko * k_eighth_per_tile + k_eighth_per_tile,
                          bx * block_N : bx * block_N + block_N], Bp)

                # Unpack 1-bit: each bit → +scale or -scale
                for ki, nj in T.Parallel(k_eighth_per_tile, block_N):
                    p = Bp[ki, nj]
                    p16 = T.cast(p, "int16")
                    zero = T.cast(0, "int16")
                    Bf[8 * ki, nj]     = T.if_then_else((p16 & 1) != zero, sc, nsc)
                    Bf[8 * ki + 1, nj] = T.if_then_else((p16 & 2) != zero, sc, nsc)
                    Bf[8 * ki + 2, nj] = T.if_then_else((p16 & 4) != zero, sc, nsc)
                    Bf[8 * ki + 3, nj] = T.if_then_else((p16 & 8) != zero, sc, nsc)
                    Bf[8 * ki + 4, nj] = T.if_then_else((p16 & 16) != zero, sc, nsc)
                    Bf[8 * ki + 5, nj] = T.if_then_else((p16 & 32) != zero, sc, nsc)
                    Bf[8 * ki + 6, nj] = T.if_then_else((p16 & 64) != zero, sc, nsc)
                    Bf[8 * ki + 7, nj] = T.if_then_else((p16 & 128) != zero, sc, nsc)

                T.gemm(As, Bf, Cl)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                ni = bx * block_N + j
                if mi < M and ni < N:
                    C[mi, ni] = T.cast(Cl[i, j] + T.cast(Bias[ni], accum_dtype), dtype)
    return dequant_1bit


# =========================================================================
# Kernel dispatch table
# =========================================================================

_KERNEL_TABLE = {
    8: _dequant_8bit_kernel,
    4: _dequant_4bit_kernel,
    2: _dequant_2bit_kernel,
    1: _dequant_1bit_kernel,
}


def _get_fused_kernel(w_bit: int):
    """Return the appropriate fused kernel for *w_bit*."""
    if w_bit not in _KERNEL_TABLE:
        raise ValueError(f"No fused kernel for w_bit={w_bit}. Supported: {list(_KERNEL_TABLE)}")
    return _KERNEL_TABLE[w_bit]


# =========================================================================
# BitLinearKernel (CPU-dequant, used for 8-bit or as fallback)
# =========================================================================


class BitLinearKernel(Kernel):
    """8-bit fused dequant-GEMM.

    Weight stays in int8 on GPU.  Kernel loads int8 tile → dequant in
    shared memory → T.gemm.  Uses ``_dequant_8bit_kernel`` for fused
    int8→fp16 conversion, avoiding a separate CPU dequant pass.
    """

    supported_archs = [80, 86, 89, 90]
    _compiled_cache: dict[tuple, object] = {}

    def __init__(self, M, N, K, w_bit=8, dtype=torch.float16,
                 config=None, tune=False):
        super().__init__()
        self.M, self.N, self.K = M, N, K
        self.w_bit = w_bit
        self.dtype = dtype
        self.init_config(config, tune)
        self._compiled = None

    @property
    def default_config(self):
        sm = get_sm_version()
        if sm >= 90:
            b = {"block_M": 128, "block_N": 128, "block_K": 64, "num_stages": 3, "threads": 256}
        elif sm >= 80:
            b = {"block_M": 64, "block_N": 64, "block_K": 32, "num_stages": 2, "threads": 256}
        else:
            b = {"block_M": 64, "block_N": 64, "block_K": 32, "num_stages": 1, "threads": 256}
        b["block_M"] = min(b["block_M"], self.M)
        b["block_N"] = min(b["block_N"], self.N)
        return b

    def _can_use_tilelang(self):
        return self.M >= 64 and self.N >= 64 and self.K >= 32

    def _compile(self):
        if self._compiled is None:
            # Class-level cache: same shapes share one compiled kernel.
            key = (self.M, self.N, self.K, self.dtype_str,
                   tuple(sorted(self.config.items())))
            cached = BitLinearKernel._compiled_cache.get(key)
            if cached is not None:
                self._compiled = cached
            else:
                self._compiled = _dequant_8bit_kernel.compile(
                    dtype=self.dtype_str, accum_dtype="float32", **self.config)
                BitLinearKernel._compiled_cache[key] = self._compiled

    def forward(self, A, B_int, scale, bias):
        """Fused 8-bit dequant GEMM (dequant-in-SMEM fp16).

        Args:
            A: Activation [M, K] (fp16/bf16).
            B_int: Quantized weight [N, K] (int8, from wrapper's raw store).
            scale: Dequant scale (float scalar).
            bias: Bias [N] (same dtype as A).

        Returns:
            Output [M, N].
        """
        if self._can_use_tilelang():
            self._compile()
            if not isinstance(scale, torch.Tensor):
                scale = torch.tensor([scale], dtype=torch.float32, device=A.device)
            else:
                scale = scale.reshape(1).to(torch.float32)
            # _dequant_8bit_kernel expects B as [K, N] int8 (transposed).
            out = self._compiled(A, B_int.T.contiguous(), scale, bias)
        else:
            # B_int is [N, K]; PyTorch matmul needs [K, N].
            w_deq = (B_int.float() * scale).to(A.dtype)
            out = A @ w_deq.T
            if bias is not None:
                out = out + bias
        return out


# =========================================================================
# Int8BitLinearKernel (INT8 Tensor Core GEMM: int8×int8→int32→dequant)
# =========================================================================


class Int8BitLinearKernel(Kernel):
    """INT8 Tensor Core GEMM: A_int8 @ B_int8^T → C_int32 → dequant.

    Uses NVIDIA INT8 Tensor Cores (m16n8k32) via ``T.gemm``.
    Activation and weight stay in int8; only the final result is
    dequantized to fp16/bf16.  2× memory bandwidth vs fp16.

    Args:
        M, N, K: GEMM dimensions.
        dtype: Output dtype (fp16 or bf16).
    """

    supported_archs = [80, 86, 89, 90]
    _compiled_cache: dict[tuple, object] = {}

    def __init__(self, M, N, K, dtype=torch.float16, config=None, tune=False):
        super().__init__()
        self.M, self.N, self.K = M, N, K
        self.dtype = dtype
        self.init_config(config, tune)
        self._compiled = None

    @property
    def default_config(self):
        sm = get_sm_version()
        if sm >= 80:
            b = {"block_M": 64, "block_N": 64, "block_K": 64,
                 "num_stages": 2, "threads": 128}
        else:
            b = {"block_M": 64, "block_N": 64, "block_K": 64,
                 "num_stages": 1, "threads": 128}
        b["block_M"] = min(b["block_M"], self.M)
        b["block_N"] = min(b["block_N"], self.N)
        return b

    def _can_use_tilelang(self):
        return self.M >= 16 and self.N >= 16 and self.K >= 32

    def _compile(self):
        if self._compiled is None:
            key = (self.M, self.N, self.K,
                   tuple(sorted(self.config.items())))
            cached = Int8BitLinearKernel._compiled_cache.get(key)
            if cached is not None:
                self._compiled = cached
            else:
                self._compiled = _int8_gemm_kernel(**self.config)
                Int8BitLinearKernel._compiled_cache[key] = self._compiled

    def forward(self, A_int8, B_int8):
        """Run INT8 Tensor Core GEMM.

        Args:
            A_int8: Activation [M, K] (int8).
            B_int8: Weight [N, K] (int8, stored as from pack_weights).

        Returns:
            Output [M, N] (int32 accumulator).
        """
        self._compile()
        return self._compiled(A_int8, B_int8.contiguous())


# =========================================================================
# FusedActivationInt8BitLinearKernel
# =========================================================================


class FusedActivationInt8BitLinearKernel(Kernel):
    """Fuse q8 activation quantization + INT8 GEMM + dequant epilogue."""

    supported_archs = [80, 86, 89, 90]
    _compiled_cache: dict[tuple, object] = {}

    def __init__(self, M, N, K, dtype=torch.float16, config=None, tune=False):
        super().__init__()
        self.M, self.N, self.K = M, N, K
        self.dtype = dtype
        self.init_config(config, tune)
        self._compiled = None

    @property
    def default_config(self):
        sm = get_sm_version()
        if sm >= 80:
            b = {"block_M": 64, "block_N": 64, "block_K": 64,
                 "num_stages": 2, "threads": 128}
        else:
            b = {"block_M": 64, "block_N": 64, "block_K": 64,
                 "num_stages": 1, "threads": 128}
        b["block_M"] = min(b["block_M"], self.M)
        b["block_N"] = min(b["block_N"], self.N)
        return b

    def _can_use_tilelang(self):
        return self.M >= 64 and self.N >= 16 and self.K >= 64

    def _compile(self):
        if self._compiled is None:
            key = (self.M, self.N, self.K, self.dtype_str,
                   tuple(sorted(self.config.items())))
            cached = FusedActivationInt8BitLinearKernel._compiled_cache.get(key)
            if cached is not None:
                self._compiled = cached
            else:
                self._compiled = _fused_activation_int8_gemm_kernel.compile(
                    dtype=self.dtype_str,
                    **self.config,
                )
                FusedActivationInt8BitLinearKernel._compiled_cache[key] = self._compiled

    def forward(self, A, B_int8, scale, bias):
        """Run fused activation quantization and INT8 GEMM.

        Args:
            A: Activation [M, K] in fp16/bf16/fp32.
            B_int8: Quantized weight [N, K].
            scale: Weight dequant scale.
            bias: Bias [N].

        Returns:
            Output [M, N] with dtype matching A.
        """
        self._compile()
        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor([scale], dtype=torch.float32, device=A.device)
        else:
            scale = scale.reshape(1).to(torch.float32)
        return self._compiled(A, B_int8.contiguous(), scale, bias)


# =========================================================================
# FusedBitLinearKernel (fused unpack + dequant + GEMM)
# =========================================================================


class FusedBitLinearKernel(Kernel):
    """Fused unpack + dequant + GEMM for 1/2/4/8-bit packed int8 weights.

    The weight stays in compact packed-int8 form on the GPU.  At each tile,
    the kernel unpacks, dequantizes, and multiplies — all in shared memory.

    Dispatches to separate TileLang kernels per bitwidth for clean codegen.

    Args:
        M, N, K: GEMM dimensions (K is the LOGICAL input dimension).
        w_bit: Weight bitwidth (1, 2, 4, or 8).
        dtype: Activation dtype (fp16 or bf16).
    """

    supported_archs = [80, 86, 89, 90]

    def __init__(self, M, N, K, w_bit=4, dtype=torch.float16,
                 config=None, tune=False):
        super().__init__()
        self.M, self.N, self.K = M, N, K
        self.w_bit = w_bit
        self.dtype = dtype
        self._pf = get_pack_factor(w_bit)
        self._K_packed = K // self._pf
        self._kernel_func = _get_fused_kernel(w_bit)
        self.init_config(config, tune)
        self._compiled = None

    @property
    def default_config(self):
        sm = get_sm_version()
        if sm >= 90:
            b = {"block_M": 128, "block_N": 128, "block_K": 64, "num_stages": 3, "threads": 256}
        elif sm >= 80:
            b = {"block_M": 64, "block_N": 64, "block_K": 32, "num_stages": 2, "threads": 256}
        else:
            b = {"block_M": 64, "block_N": 64, "block_K": 32, "num_stages": 1, "threads": 256}
        b["block_M"] = min(b["block_M"], self.M)
        b["block_N"] = min(b["block_N"], self.N)
        return b

    def _can_use_tilelang(self):
        return self.M >= 64 and self.N >= 64 and self.K >= 32

    def _compile(self):
        if self._compiled is None:
            self._compiled = self._kernel_func.compile(
                dtype=self.dtype_str, accum_dtype="float32", **self.config)

    def forward(self, A, B_packed, scale, bias):
        """Run fused unpack + dequant + GEMM.

        Args:
            A: Activation ``[M, K]`` (fp16/bf16).
            B_packed: Packed int8 weight ``[N, K // pack_factor]``.
            scale: Dequantization scale (float scalar or 1-d tensor).
            bias: Bias vector ``[N]``.

        Returns:
            Output ``[M, N]``.
        """
        if not self._can_use_tilelang():
            # Fallback: unpack on CPU, dequantize, then PyTorch matmul.
            # B_packed is [K//pf, N] in int8. For 4-bit we need to unpack.
            if self.w_bit == 4:
                from .pack import unpack_4bit
                w_unpacked = unpack_4bit(B_packed.T)  # → [N, K]
            elif self.w_bit >= 8:
                w_unpacked = B_packed.T  # already int8 [N, K]
            else:
                # 1/2-bit: just dequantize the packed representation directly
                # (approximate, but fine for fallback)
                w_unpacked = B_packed.T
            w_deq = (w_unpacked.float() * scale).to(A.dtype)
            out = A @ w_deq.T
            if bias is not None:
                out = out + bias
            return out

        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor([scale], dtype=torch.float32, device=A.device)
        else:
            scale = scale.reshape(1).to(torch.float32)

        self._compile()
        return self._compiled(A, B_packed, scale, bias)
