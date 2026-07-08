"""Fused im2col + unpack + dequant + GEMM kernels for ``BitConv2d`` layers.

Follows the ``ref/tilelang/examples/convolution/`` pattern:
- Input: NHWC layout (wrapper handles NCHW ↔ NHWC).
- Weight: packed int8, transposed to [K//pf, F] for GEMM.
- Uses ``T.im2col`` to extract patches, then fuses unpack, dequant, and GEMM.

Separate kernels per bitwidth (8, 4, 2, 1) for clean, optimised codegen.
"""

import tilelang
import tilelang.language as T
import torch

from .kernel_base import Kernel, get_sm_version

__all__ = ["BitConv2dKernel", "FusedBitConv2dKernel"]


# =========================================================================
# Module-level TileLang conv kernels (one per bitwidth)
# =========================================================================


def _conv_output_size(H, W, K, stride, padding, dilation):
    """Compute output spatial dimensions."""
    OH = (H + 2 * padding - dilation * (K - 1) - 1) // stride + 1
    OW = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1
    return OH, OW


def _padded_K_total(C, KH, KW, pack_factor):
    """Return K_total rounded up so the packed dimension is SIMD-aligned."""
    K_orig = C * KH * KW
    K_align = pack_factor * 16
    return ((K_orig + K_align - 1) // K_align) * K_align


# ---- 8-bit fused ----


@tilelang.jit(out_idx=[4])
def _conv2d_8bit_kernel(
    N, C, H, W, F, KH, KW, stride, padding, dilation,
    block_M=64, block_N=64, block_K=32,
    num_stages=2, threads=256,
    dtype="float16", accum_dtype="float32",
):
    """Fused im2col + dequant + GEMM for 8-bit packed weights.

    Input:  A [N, H, W, C] (NHWC)
    Weight: B [C*KH*KW, F] (int8, transposed)
    Output: C_out [N, OH, OW, F] (NHWC)
    """
    OH, OW = _conv_output_size(H, W, KH, stride, padding, dilation)
    M_total = N * OH * OW
    K_total = _padded_K_total(C, KH, KW, 1)  # pf=1 for 8-bit

    @T.prim_func
    def conv2d_8bit(
        A: T.Tensor((N, H, W, C), dtype),
        B: T.Tensor((K_total, F), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((F,), dtype),
        C_out: T.Tensor((N, OH, OW, F), dtype),
    ):
        with T.Kernel(
            T.ceildiv(F, block_N), T.ceildiv(M_total, block_M), threads=threads
        ) as (bx, by):
            A_col = T.alloc_shared((block_M, block_K), dtype)
            B_int = T.alloc_shared((block_K, block_N), "int8")
            B_fp = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            sc = T.cast(S[0], dtype)

            for k_iter in T.Pipelined(T.ceildiv(K_total, block_K), num_stages=num_stages):
                T.im2col(A, A_col, by, k_iter, KH, stride, dilation, padding)
                T.copy(B[k_iter * block_K : k_iter * block_K + block_K,
                          bx * block_N : bx * block_N + block_N], B_int)
                for i, j in T.Parallel(block_K, block_N):
                    B_fp[i, j] = T.cast(B_int[i, j], dtype) * sc
                T.gemm(A_col, B_fp, C_local)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                nj = bx * block_N + j
                if mi < M_total and nj < F:
                    val = T.cast(C_local[i, j] + T.cast(Bias[nj], accum_dtype), dtype)
                    n = mi // (OH * OW)
                    rem = mi % (OH * OW)
                    oh = rem // OW
                    ow = rem % OW
                    C_out[n, oh, ow, nj] = val
    return conv2d_8bit


# ---- 4-bit fused ----


@tilelang.jit(out_idx=[4])
def _conv2d_4bit_kernel(
    N, C, H, W, F, KH, KW, stride, padding, dilation,
    block_M=64, block_N=64, block_K=32,
    num_stages=2, threads=256,
    dtype="float16", accum_dtype="float32",
):
    """Fused im2col + unpack-4bit + dequant + GEMM.

    Weight B is [C*KH*KW//2, F] with 2×4-bit per byte.
    """
    OH, OW = _conv_output_size(H, W, KH, stride, padding, dilation)
    M_total = N * OH * OW
    K_total = _padded_K_total(C, KH, KW, 2)  # pf=1 for 8-bit
    K_half = K_total // 2

    @T.prim_func
    def conv2d_4bit(
        A: T.Tensor((N, H, W, C), dtype),
        B: T.Tensor((K_half, F), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((F,), dtype),
        C_out: T.Tensor((N, OH, OW, F), dtype),
    ):
        with T.Kernel(
            T.ceildiv(F, block_N), T.ceildiv(M_total, block_M), threads=threads
        ) as (bx, by):
            A_col = T.alloc_shared((block_M, block_K), dtype)
            B_packed = T.alloc_shared((block_K // 2, block_N), "int8")
            B_fp = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            sc = T.cast(S[0], dtype)

            half_K_tile = block_K // 2
            for k_iter in T.Pipelined(T.ceildiv(K_half, half_K_tile), num_stages=num_stages):
                T.im2col(A, A_col, by, k_iter, KH, stride, dilation, padding)
                T.copy(B[k_iter * half_K_tile : k_iter * half_K_tile + half_K_tile,
                          bx * block_N : bx * block_N + block_N], B_packed)
                for ki, fj in T.Parallel(half_K_tile, block_N):
                    p = B_packed[ki, fj]
                    lo = (p << 4) >> 4
                    hi = p >> 4
                    B_fp[2 * ki, fj] = T.cast(lo, dtype) * sc
                    B_fp[2 * ki + 1, fj] = T.cast(hi, dtype) * sc
                T.gemm(A_col, B_fp, C_local)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                nj = bx * block_N + j
                if mi < M_total and nj < F:
                    val = T.cast(C_local[i, j] + T.cast(Bias[nj], accum_dtype), dtype)
                    n = mi // (OH * OW)
                    rem = mi % (OH * OW)
                    oh = rem // OW
                    ow = rem % OW
                    C_out[n, oh, ow, nj] = val
    return conv2d_4bit


# ---- 2-bit fused ----


@tilelang.jit(out_idx=[4])
def _conv2d_2bit_kernel(
    N, C, H, W, F, KH, KW, stride, padding, dilation,
    block_M=64, block_N=64, block_K=32,
    num_stages=2, threads=256,
    dtype="float16", accum_dtype="float32",
):
    """Fused im2col + unpack-2bit + dequant + GEMM.

    Weight B is [C*KH*KW//4, F] with 4×2-bit per byte.
    """
    OH, OW = _conv_output_size(H, W, KH, stride, padding, dilation)
    M_total = N * OH * OW
    K_total = _padded_K_total(C, KH, KW, 4)  # pf=1 for 8-bit
    K_quarter = K_total // 4

    @T.prim_func
    def conv2d_2bit(
        A: T.Tensor((N, H, W, C), dtype),
        B: T.Tensor((K_quarter, F), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((F,), dtype),
        C_out: T.Tensor((N, OH, OW, F), dtype),
    ):
        with T.Kernel(
            T.ceildiv(F, block_N), T.ceildiv(M_total, block_M), threads=threads
        ) as (bx, by):
            A_col = T.alloc_shared((block_M, block_K), dtype)
            B_packed = T.alloc_shared((block_K // 4, block_N), "int8")
            B_fp = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            sc = T.cast(S[0], dtype)

            quarter_K_tile = block_K // 4
            for k_iter in T.Pipelined(T.ceildiv(K_quarter, quarter_K_tile), num_stages=num_stages):
                T.im2col(A, A_col, by, k_iter, KH, stride, dilation, padding)
                T.copy(B[k_iter * quarter_K_tile : k_iter * quarter_K_tile + quarter_K_tile,
                          bx * block_N : bx * block_N + block_N], B_packed)
                for ki, fj in T.Parallel(quarter_K_tile, block_N):
                    p = B_packed[ki, fj]
                    B_fp[4 * ki, fj] = T.cast((p << 6) >> 6, dtype) * sc
                    B_fp[4 * ki + 1, fj] = T.cast((p << 4) >> 6, dtype) * sc
                    B_fp[4 * ki + 2, fj] = T.cast((p << 2) >> 6, dtype) * sc
                    B_fp[4 * ki + 3, fj] = T.cast(p >> 6, dtype) * sc
                T.gemm(A_col, B_fp, C_local)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                nj = bx * block_N + j
                if mi < M_total and nj < F:
                    val = T.cast(C_local[i, j] + T.cast(Bias[nj], accum_dtype), dtype)
                    n = mi // (OH * OW)
                    rem = mi % (OH * OW)
                    oh = rem // OW
                    ow = rem % OW
                    C_out[n, oh, ow, nj] = val
    return conv2d_2bit


# ---- 1-bit fused ----


@tilelang.jit(out_idx=[4])
def _conv2d_1bit_kernel(
    N, C, H, W, F, KH, KW, stride, padding, dilation,
    block_M=64, block_N=64, block_K=32,
    num_stages=2, threads=256,
    dtype="float16", accum_dtype="float32",
):
    """Fused im2col + unpack-1bit + dequant + GEMM.

    Weight B is [C*KH*KW//8, F] with 8×1-bit per byte (±scale).
    """
    OH, OW = _conv_output_size(H, W, KH, stride, padding, dilation)
    M_total = N * OH * OW
    K_orig = C * KH * KW
    K_total = _padded_K_total(C, KH, KW, 8)  # pf=1 for 8-bit
    K_eighth = K_total // 8

    @T.prim_func
    def conv2d_1bit(
        A: T.Tensor((N, H, W, C), dtype),
        B: T.Tensor((K_eighth, F), "int8"),
        S: T.Tensor((1,), "float32"),
        Bias: T.Tensor((F,), dtype),
        C_out: T.Tensor((N, OH, OW, F), dtype),
    ):
        with T.Kernel(
            T.ceildiv(F, block_N), T.ceildiv(M_total, block_M), threads=threads
        ) as (bx, by):
            A_col = T.alloc_shared((block_M, block_K), dtype)
            B_packed = T.alloc_shared((block_K // 8, block_N), "int8")
            B_fp = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            sc = T.cast(S[0], dtype)
            nsc = T.cast(-S[0], dtype)

            eighth_K_tile = block_K // 8
            for k_iter in T.Pipelined(T.ceildiv(K_eighth, eighth_K_tile), num_stages=num_stages):
                T.im2col(A, A_col, by, k_iter, KH, stride, dilation, padding)
                T.copy(B[k_iter * eighth_K_tile : k_iter * eighth_K_tile + eighth_K_tile,
                          bx * block_N : bx * block_N + block_N], B_packed)
                for ki, fj in T.Parallel(eighth_K_tile, block_N):
                    p = B_packed[ki, fj]
                    p16 = T.cast(p, "int16")
                    zero16 = T.cast(0, "int16")
                    k_base = k_iter * block_K + 8 * ki
                    B_fp[8 * ki, fj] = T.if_then_else(
                        k_base < K_orig,
                        T.if_then_else((p16 & 1) != zero16, sc, nsc),
                        T.cast(0, dtype),
                    )
                    B_fp[8 * ki + 1, fj] = T.if_then_else(
                        k_base + 1 < K_orig,
                        T.if_then_else((p16 & 2) != zero16, sc, nsc),
                        T.cast(0, dtype),
                    )
                    B_fp[8 * ki + 2, fj] = T.if_then_else(
                        k_base + 2 < K_orig,
                        T.if_then_else((p16 & 4) != zero16, sc, nsc),
                        T.cast(0, dtype),
                    )
                    B_fp[8 * ki + 3, fj] = T.if_then_else(
                        k_base + 3 < K_orig,
                        T.if_then_else((p16 & 8) != zero16, sc, nsc),
                        T.cast(0, dtype),
                    )
                    B_fp[8 * ki + 4, fj] = T.if_then_else(
                        k_base + 4 < K_orig,
                        T.if_then_else((p16 & 16) != zero16, sc, nsc),
                        T.cast(0, dtype),
                    )
                    B_fp[8 * ki + 5, fj] = T.if_then_else(
                        k_base + 5 < K_orig,
                        T.if_then_else((p16 & 32) != zero16, sc, nsc),
                        T.cast(0, dtype),
                    )
                    B_fp[8 * ki + 6, fj] = T.if_then_else(
                        k_base + 6 < K_orig,
                        T.if_then_else((p16 & 64) != zero16, sc, nsc),
                        T.cast(0, dtype),
                    )
                    B_fp[8 * ki + 7, fj] = T.if_then_else(
                        k_base + 7 < K_orig,
                        T.if_then_else((p16 & 128) != zero16, sc, nsc),
                        T.cast(0, dtype),
                    )
                T.gemm(A_col, B_fp, C_local)

            for i, j in T.Parallel(block_M, block_N):
                mi = by * block_M + i
                nj = bx * block_N + j
                if mi < M_total and nj < F:
                    val = T.cast(C_local[i, j] + T.cast(Bias[nj], accum_dtype), dtype)
                    n = mi // (OH * OW)
                    rem = mi % (OH * OW)
                    oh = rem // OW
                    ow = rem % OW
                    C_out[n, oh, ow, nj] = val
    return conv2d_1bit


# =========================================================================
# Kernel dispatch
# =========================================================================

_CONV_KERNEL_TABLE = {
    8: _conv2d_8bit_kernel,
    4: _conv2d_4bit_kernel,
    2: _conv2d_2bit_kernel,
    1: _conv2d_1bit_kernel,
}


# =========================================================================
# BitConv2dKernel (CPU dequant — fallback / baseline)
# =========================================================================


class BitConv2dKernel(Kernel):
    """CPU-dequant + PyTorch conv2d (baseline)."""

    supported_archs = [80, 86, 89, 90]

    def __init__(self, N, C, H, W, F, KH=3, KW=3, stride=1, padding=1,
                 dilation=1, w_bit=8, dtype=torch.float16, config=None, tune=False,
                 groups=1):
        super().__init__()
        self.N, self.C, self.H, self.W = N, C, H, W
        self.F, self.KH, self.KW = F, KH, KW
        self.stride, self.padding, self.dilation = stride, padding, dilation
        self.w_bit = w_bit
        self.dtype = dtype
        self.groups = groups
        self.config = config or {}

    def _compile(self) -> None:
        """No-op: BitConv2dKernel uses PyTorch conv2d directly."""

    def forward(self, A, B_int, scale, bias):
        """A: [N, H, W, C] (NHWC), B_int: [K_padded, F] (HWCF-flat), scale: [1], bias: [F]."""
        Cg = self.C  # channels per group
        K_orig = Cg * self.KH * self.KW
        w_deq = (B_int[:K_orig].float() * scale).to(A.dtype)
        # Reshape to [KH, KW, Cg, F] then to [F, Cg, KH, KW] (OIHW)
        w_4d = w_deq.reshape(self.KH, self.KW, Cg, self.F).permute(3, 2, 0, 1)
        return torch.nn.functional.conv2d(
            A.permute(0, 3, 1, 2), w_4d, bias,
            stride=self.stride, padding=self.padding, dilation=self.dilation,
            groups=self.groups,
        ).permute(0, 2, 3, 1)


# =========================================================================
# FusedBitConv2dKernel
# =========================================================================


class FusedBitConv2dKernel(Kernel):
    """Fused im2col + unpack + dequant + GEMM for packed int8 conv weights.

    Input/output in NHWC layout (wrapper handles NCHW ↔ NHWC).
    Weight stored packed as [K_total // pack_factor, F].

    Args:
        N, C, H, W: Input dimensions (NHWC).
        F: Output channels.
        KH, KW: Kernel size.
        stride, padding, dilation: Conv parameters.
        w_bit: Weight bitwidth (1, 2, 4, or 8).
        dtype: Compute dtype.
    """

    supported_archs = [80, 86, 89, 90]

    def __init__(self, N, C, H, W, F, KH=3, KW=3, stride=1, padding=1,
                 dilation=1, w_bit=4, dtype=torch.float16, config=None, tune=False):
        super().__init__()
        self.N, self.C, self.H, self.W = N, C, H, W
        self.F, self.KH, self.KW = F, KH, KW
        self.stride, self.padding, self.dilation = stride, padding, dilation
        self.w_bit = w_bit
        self.dtype = dtype
        self._pf = 8 // w_bit if w_bit < 8 else 1
        self._kernel_func = _CONV_KERNEL_TABLE[w_bit]
        self.init_config(config, tune)
        self._compiled = None

    @property
    def default_config(self):
        sm = get_sm_version()
        if sm >= 90:
            b = {"block_M": 64, "block_N": 128, "block_K": 32, "num_stages": 3, "threads": 256}
        elif sm >= 80:
            b = {"block_M": 64, "block_N": 64, "block_K": 32, "num_stages": 2, "threads": 256}
        else:
            b = {"block_M": 64, "block_N": 64, "block_K": 32, "num_stages": 1, "threads": 256}
        # Constrain spatial tile to problem dimensions.
        # N.B.: block_N must NOT be clamped for 4/2-bit kernels — they
        # require alignment to pack-aware multiples (≥32 for warp tiles).
        OH, OW = _conv_output_size(self.H, self.W, self.KH, self.stride, self.padding, self.dilation)
        M_total = self.N * OH * OW
        b["block_M"] = min(b["block_M"], M_total)
        return b

    def _compile(self):
        if self._compiled is None:
            self._compiled = self._kernel_func.compile(
                N=self.N, C=self.C, H=self.H, W=self.W,
                F=self.F, KH=self.KH, KW=self.KW,
                stride=self.stride, padding=self.padding, dilation=self.dilation,
                dtype=self.dtype_str, accum_dtype="float32",
                **self.config,
            )

    def forward(self, A, B_packed, scale, bias):
        """A: [N, H, W, C] (NHWC), B_packed: [K_total//pf, F], scale: [1], bias: [F]."""
        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor([scale], dtype=torch.float32, device=A.device)
        else:
            scale = scale.reshape(1).to(torch.float32)
        self._compile()
        return self._compiled(A, B_packed, scale, bias)
