"""Flash attention kernel for CCT models.

Directly imports the reference implementation from
``ref/tilelang/examples/flash_attention/`` and wraps it for MiCoTile.

The reference kernel is used verbatim (only the function name is changed
from ``main`` to ``flash_attn_mha`` to avoid cache collisions).
"""

import sys
from typing import Optional

import tilelang
import tilelang.language as T
import torch

from .kernel_base import Kernel

__all__ = ["FlashAttentionKernel"]

_LOG2E = 1.4426950408889634

# =========================================================================
# Reference flash attention — adapted from example_mha_fwd_bhsd.py
# =========================================================================


@tilelang.jit(
    out_idx=[3],
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)
def _flashattn(
    heads,
    seq_len,
    dim,
    block_M=64,
    block_N=64,
    num_stages=1,
    threads=128,
):
    """Flash attention: O = softmax(Q @ K^T / sqrt(dim)) @ V.

    Batch size is inferred dynamically from input tensors.
    Adapted from ``ref/.../example_mha_fwd_bhsd.py``.
    """
    batch = T.int32()
    scale = (1.0 / dim) ** 0.5 * _LOG2E
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def flash_attn_mha(
        Q: T.Tensor((batch, heads, seq_len, dim), dtype),
        K: T.Tensor((batch, heads, seq_len, dim), dtype),
        V: T.Tensor((batch, heads, seq_len, dim), dtype),
        Output: T.Tensor((batch, heads, seq_len, dim), dtype),
    ):
        with T.Kernel(
            T.ceildiv(seq_len, block_M), heads, batch, threads=threads
        ) as (bx, by, bz):
            Q_shared = T.alloc_shared([block_M, dim], dtype)
            K_shared = T.alloc_shared([block_N, dim], dtype)
            V_shared = T.alloc_shared([block_N, dim], dtype)
            O_shared = T.alloc_shared([block_M, dim], dtype)
            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_s_cast = T.alloc_fragment([block_M, block_N], dtype)
            acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)

            T.copy(
                Q[bz, by, bx * block_M : (bx + 1) * block_M, :],
                Q_shared,
            )
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum_dtype))

            loop_range = T.ceildiv(seq_len, block_N)

            for k in T.Pipelined(loop_range, num_stages=num_stages):
                T.copy(
                    K[bz, by, k * block_N : (k + 1) * block_N, :],
                    K_shared,
                )
                # Non-causal: mask OOB positions at the tail.
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.if_then_else(
                        k * block_N + j < seq_len,
                        T.cast(0, accum_dtype),
                        -T.infinity(accum_dtype),
                    )
                T.gemm(
                    Q_shared, K_shared, acc_s,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )

                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity(accum_dtype))
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(block_M):
                    scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                for i in T.Parallel(block_M):
                    scores_scale[i] = T.exp2(
                        scores_max_prev[i] * scale - scores_max[i] * scale)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.exp2(
                        acc_s[i, j] * scale - scores_max[i] * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(block_M):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                T.copy(acc_s, acc_s_cast)

                for i, j in T.Parallel(block_M, dim):
                    acc_o[i, j] *= scores_scale[i]

                T.copy(
                    V[bz, by, k * block_N : (k + 1) * block_N, :],
                    V_shared,
                )
                T.gemm(
                    acc_s_cast, V_shared, acc_o,
                    policy=T.GemmWarpPolicy.FullRow,
                )

            for i, j in T.Parallel(block_M, dim):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O_shared)
            T.copy(
                O_shared,
                Output[bz, by, bx * block_M : (bx + 1) * block_M, :],
            )

    return flash_attn_mha


# =========================================================================
# FlashAttentionKernel
# =========================================================================


class FlashAttentionKernel(Kernel):
    """Flash attention kernel for CCT models.

    Uses the reference flash attention implementation verbatim
    (``_flashattn``).  Computes QK^T, online softmax, and SV in a
    single fused TileLang kernel — O(N) memory, numerically stable.

    Args:
        B, H, N, D: Input dims (batch, heads, seq_len, head_dim).
        dtype: Activation dtype.
    """

    supported_archs = [80, 86, 89, 90]

    # Class-level cache: all instances with the same (B,H,N,D,config)
    # share one compiled kernel — avoids TileLang cache warnings.
    _compiled_cache: dict[tuple, object] = {}

    def __init__(
        self,
        B: int,
        H: int,
        N: int,
        D: int,
        dtype: torch.dtype = torch.float16,
        config: Optional[dict] = None,
        tune: bool = False,
    ) -> None:
        super().__init__()
        self.H = H
        self.N = N
        self.D = D
        self.dtype = dtype
        self.init_config(config, tune)
        self._compiled = None

    @property
    def default_config(self) -> dict:
        return {"block_M": 64, "block_N": 64, "num_stages": 1, "threads": 128}

    def _compile(self) -> None:
        if self._compiled is None:
            # Class-level cache keyed by (H, N, D, config) — batch is
            # inferred at runtime from input tensors.
            key = (self.H, self.N, self.D,
                   tuple(sorted(self.config.items())))
            cached = FlashAttentionKernel._compiled_cache.get(key)
            if cached is not None:
                self._compiled = cached
            else:
                self._compiled = _flashattn.compile(
                    self.H, self.N, self.D, **self.config)
                FlashAttentionKernel._compiled_cache[key] = self._compiled

    def forward(
        self,
        Q: torch.Tensor,  # [B, H, N, D]
        K: torch.Tensor,  # [B, H, N, D]
        V: torch.Tensor,  # [B, H, N, D]
    ) -> torch.Tensor:
        """Run flash attention. Returns [B, N, H, D] for CCT."""
        self._compile()
        Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()
        out = self._compiled(Q, K, V)  # [B, H, N, D]
        return out.transpose(1, 2).contiguous()  # → [B, N, H, D]
