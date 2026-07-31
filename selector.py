"""Kernel selection policy for MiCoTile wrappers.

The selector is intentionally conservative: TileLang kernels are used only for
shape classes where their launch and layout overhead can be amortized.  The
decision is also exposed as metadata so end-to-end reports can explain why a
model did or did not speed up.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class KernelDecision:
    op_type: str
    selected_path: str
    uses_tilelang: bool
    reason: str
    shape: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def linear_kernel_decision(
    *,
    M: int,
    N: int,
    K: int,
    w_bit: int,
    act_q: int,
    use_int8_gemm: bool,
    needs_raw_weight: bool,
    fuse_activation_quant: bool = False,
    device_type: str = "cuda",
) -> KernelDecision:
    shape = {
        "M": M,
        "N": N,
        "K": K,
        "w_bit": w_bit,
        "act_q": act_q,
        "device_type": device_type,
    }

    if device_type != "cuda":
        return KernelDecision(
            "linear",
            "torch_dequant_cpu",
            False,
            "TileLang kernels require CUDA; use PyTorch fallback on non-CUDA devices",
            shape,
        )

    if needs_raw_weight:
        uses_tilelang = M >= 64 and N >= 64 and K >= 32
        return KernelDecision(
            "linear",
            "raw_dequant_tilelang" if uses_tilelang else "raw_dequant_torch",
            uses_tilelang,
            "1-bit MiCo qweight contains exact zeros; packed binary semantics would change PTQ output",
            shape,
        )

    if w_bit >= 8:
        if (
            fuse_activation_quant
            and use_int8_gemm
            and act_q >= 8
            and M >= 64
            and N >= 16
            and K >= 64
        ):
            return KernelDecision(
                "linear",
                "int8_fused_activation_tilelang",
                True,
                "8-bit linear fuses activation quantization into the TileLang INT8 GEMM kernel",
                shape,
            )
        if use_int8_gemm and M >= 16 and N >= 16 and K >= 32:
            return KernelDecision(
                "linear",
                "int8_tensorcore_tilelang",
                True,
                "8-bit linear is large enough to amortize activation quantization and INT8 GEMM launch",
                shape,
            )
        uses_tilelang = M >= 64 and N >= 64 and K >= 32
        return KernelDecision(
            "linear",
            "int8_dequant_tilelang" if uses_tilelang else "int8_dequant_torch",
            uses_tilelang,
            "INT8 Tensor Core path disabled or too small; use dequantized PTQ-compatible path",
            shape,
        )

    if M >= 64 and N >= 64 and K >= 32:
        return KernelDecision(
            "linear",
            "packed_lowbit_tilelang",
            True,
            "low-bit packed GEMM is large enough to amortize unpack/dequant launch overhead",
            shape,
        )

    return KernelDecision(
        "linear",
        "lowbit_dequant_torch",
        False,
        "shape is too small for current packed TileLang GEMM; use raw qweight fallback to avoid slowdown",
        shape,
    )


def conv2d_kernel_decision(
    *,
    N: int,
    C: int,
    H: int,
    W: int,
    F: int,
    KH: int,
    KW: int,
    groups: int,
    w_bit: int,
    act_q: int,
    needs_raw_weight: bool,
    device_type: str = "cuda",
) -> KernelDecision:
    K = C * KH * KW
    shape = {
        "N": N,
        "C": C,
        "H": H,
        "W": W,
        "F": F,
        "KH": KH,
        "KW": KW,
        "groups": groups,
        "w_bit": w_bit,
        "act_q": act_q,
        "device_type": device_type,
    }

    if device_type != "cuda":
        return KernelDecision(
            "conv2d",
            "torch_conv2d_cpu",
            False,
            "TileLang kernels require CUDA; use PyTorch fallback on non-CUDA devices",
            shape,
        )

    if w_bit >= 8:
        return KernelDecision(
            "conv2d",
            "torch_conv2d_dequant",
            False,
            "8-bit conv keeps PyTorch conv2d baseline until a fused path is proven faster end-to-end",
            shape,
        )

    if needs_raw_weight:
        return KernelDecision(
            "conv2d",
            "torch_conv2d_raw_dequant",
            False,
            "1-bit MiCo qweight contains exact zeros; packed binary conv would change PTQ output",
            shape,
        )

    if groups != 1:
        return KernelDecision(
            "conv2d",
            "torch_grouped_conv2d_dequant",
            False,
            "grouped/depthwise conv would require one launch per group in the current fused path",
            shape,
        )

    if F < 32:
        return KernelDecision(
            "conv2d",
            "torch_conv2d_dequant",
            False,
            "too few output channels for current im2col+GEMM TileLang path",
            shape,
        )

    if N * H * W >= 256 and F >= 32 and K >= 16:
        return KernelDecision(
            "conv2d",
            "packed_im2col_tilelang",
            True,
            "regular low-bit conv is large enough for fused im2col+unpack+GEMM",
            shape,
        )

    return KernelDecision(
        "conv2d",
        "torch_conv2d_dequant",
        False,
        "spatial problem is too small for current fused im2col TileLang path",
        shape,
    )


def attention_kernel_decision(*, B: int, H: int, N: int, D: int) -> KernelDecision:
    return KernelDecision(
        "attention",
        "flash_attention_tilelang",
        True,
        "AttentionScore is replaced by fused TileLang flash attention",
        {"B": B, "H": H, "N": N, "D": D},
    )
