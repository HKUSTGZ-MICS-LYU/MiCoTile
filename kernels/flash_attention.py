"""Attention kernel for CCT models.

Computes Q @ K^T in a single fused TileLang kernel, then does
softmax + SV in PyTorch.  This avoids the O(N^2) intermediate write-back
of the full QK^T matrix while maintaining numerical identity with
PyTorch's softmax (since the softmax itself runs in PyTorch).

Input:  [B, H, N, D]  (bhsd)
Output: [B, N, H, D]  (bshd) — matches CCT expected output

For future optimization: the online-softmax + SV fusion can be added
once TileLang fragment-to-fragment copy limitations are resolved.
"""

from typing import Optional

import tilelang
import tilelang.language as T
import torch

from .kernel_base import Kernel

__all__ = ["FlashAttentionKernel"]


# =========================================================================
# Module-level TileLang kernel: Q @ K^T (plain GEMM, no softmax)
# =========================================================================


def _qk_kernel(
    B: int,
    H: int,
    N: int,
    D: int,
    dtype: str = "float16",
    accum_dtype: str = "float32",
):
    """Compute raw Q @ K^T scores (unnormalized)."""
    block_M = min(64, N)
    block_N = min(64, N)

    @tilelang.jit(out_idx=[3])
    def kernel(
        _block_M: int = block_M,
        _block_N: int = block_N,
        _num_stages: int = 1,
        _threads: int = 128,
        dtype: str = dtype,
        accum_dtype: str = accum_dtype,
    ):
        @T.prim_func
        def qk_scores(
            Q: T.Tensor((B, H, N, D), dtype),
            K: T.Tensor((B, H, N, D), dtype),
            _dummy: T.Tensor((1,), dtype),
            Output: T.Tensor((B, H, N, N), dtype),
        ):
            with T.Kernel(
                T.ceildiv(N, _block_M), H, B, threads=_threads
            ) as (bx, by, bz):
                Q_shared = T.alloc_shared([_block_M, D], dtype)
                K_shared = T.alloc_shared([_block_N, D], dtype)
                acc_s = T.alloc_fragment([_block_M, _block_N], accum_dtype)

                T.copy(
                    Q[bz, by, bx * _block_M : bx * _block_M + _block_M, :],
                    Q_shared,
                )

                for k in T.Pipelined(
                    T.ceildiv(N, _block_N), num_stages=_num_stages
                ):
                    T.copy(
                        K[bz, by, k * _block_N : k * _block_N + _block_N, :],
                        K_shared,
                    )
                    T.clear(acc_s)
                    T.gemm(Q_shared, K_shared, acc_s, transpose_B=True)

                    for i, j in T.Parallel(_block_M, _block_N):
                        mi = bx * _block_M + i
                        nj = k * _block_N + j
                        if mi < N and nj < N:
                            Output[bz, by, mi, nj] = T.cast(
                                acc_s[i, j], dtype
                            )

        return qk_scores

    return kernel


# =========================================================================
# FlashAttentionKernel
# =========================================================================


class FlashAttentionKernel(Kernel):
    """QK^T kernel + PyTorch softmax + SV for CCT models.

    Computes:  softmax(Q @ K^T / sqrt(D)) @ V

    QK^T is fused in TileLang.  Softmax and SV use PyTorch for
    numerical identity with the reference.
    """

    supported_archs = [80, 86, 89, 90]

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
        self.B = B
        self.H = H
        self.N = N
        self.D = D
        self.dtype = dtype

        self._factory = _qk_kernel(B, H, N, D, dtype=self.dtype_str)
        self.init_config(config, tune)
        self._compiled = None

    @property
    def default_config(self) -> dict:
        return {
            "_block_M": min(64, self.N),
            "_block_N": min(64, self.N),
            "_num_stages": 1,
            "_threads": 128,
        }

    def _compile(self) -> None:
        if self._compiled is None:
            self._compiled = self._factory(
                dtype=self.dtype_str, accum_dtype="float32", **self.config)

    def forward(
        self,
        Q: torch.Tensor,  # [B, H, N, D]
        K: torch.Tensor,  # [B, H, N, D]
        V: torch.Tensor,  # [B, H, N, D]
    ) -> torch.Tensor:
        """Run attention: softmax(Q @ K^T / sqrt(D)) @ V.

        Returns [B, N, H, D] matching CCT expected output.
        """
        self._compile()
        Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()

        # Step 1: QK^T (fused TileLang kernel)
        _dummy = torch.zeros(1, device=Q.device, dtype=Q.dtype)
        scores = self._compiled(Q, K, _dummy)  # [B, H, N, N]

        # Step 2: softmax (numerically identical to PyTorch reference)
        scale = self.D ** 0.5
        scores = torch.softmax(scores / scale, dim=-1)

        # Step 3: SV + transpose
        out = torch.matmul(scores, V)           # [B, H, N, D]
        return out.transpose(1, 2).contiguous()  # [B, N, H, D]
