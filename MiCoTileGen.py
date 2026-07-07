"""MiCoTileGen — compiles a MiCoModel into a TileLang-accelerated inference module.

Walks the model's submodules, replacing ``BitLinear`` and ``BitConv2d`` layers
with TileLang wrapper modules that fuse weight dequantization into the GEMM
kernel. All other layers (ReLU, pooling, softmax, etc.) remain unchanged and
execute via native PyTorch.
"""

import copy
from typing import Optional

import torch
import torch.nn as nn

from MiCoQLayers import BitLinear, BitConv2d, activation_nquant, activation_nquant_2d

from .kernels.linear import BitLinearKernel, FusedBitLinearKernel
from .kernels.conv2d import BitConv2dKernel, FusedBitConv2dKernel
from .kernels.pack import pack_weights, get_pack_factor
from .MiCoTileModule import MiCoTileModule


# ---------------------------------------------------------------------------
# Wrapper modules — drop-in replacements for BitLinear / BitConv2d
# ---------------------------------------------------------------------------


class _BitLinearWrapper(nn.Module):
    """Replaces a ``BitLinear`` with a fused TileLang dequantize-GEMM kernel.

    At init time: quantizes and packs weights into compact int8 storage.
    At forward time: runs fused unpack + dequant + GEMM on GPU.

    Falls back to PyTorch for shapes too small for tensor cores.
    """

    def __init__(self, module: BitLinear) -> None:
        super().__init__()
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.w_bit = int(module.qtype)
        self.act_q = int(module.act_q)

        # Ensure quantized weights exist
        if module.qw is None:
            module.save_qweight()

        # ---- Pad dimensions for alignment ----
        self.N_pad = ((self.out_features + 7) // 8) * 8
        self._needs_n_slice = self.N_pad != self.out_features
        pf = get_pack_factor(self.w_bit)
        K_orig = module.qw.shape[1]
        # Pad K to multiple of max(pf * 16, pf) for SIMD alignment
        K_align = max(pf * 16, pf)
        self.K_pad = ((K_orig + K_align - 1) // K_align) * K_align
        self._needs_k_slice = self.K_pad != K_orig

        # ---- Pad and pack weight ----
        qw = module.qw.clone()
        scale = module.qw_scale.clone().to(torch.float32)
        if self._needs_k_slice or self._needs_n_slice:
            qw = torch.nn.functional.pad(
                qw,
                (0, self.K_pad - K_orig, 0, self.N_pad - self.out_features),
            )
        self._qw_packed, self._pack_factor = pack_weights(qw, self.w_bit)
        self.register_buffer("qw_packed", self._qw_packed)
        self.register_buffer("qw_scale", scale)

        # Bias
        if module.bias is not None:
            bias = module.bias.clone()
            if self._needs_n_slice:
                bias = torch.nn.functional.pad(bias, (0, self.N_pad - self.out_features))
            self.register_buffer("bias", bias)
        else:
            self.register_buffer("bias", torch.zeros(self.N_pad))

        # Kernel cache: (M, dtype) → compiled kernel
        self._kernel: dict[tuple, FusedBitLinearKernel | BitLinearKernel] = {}
        # Whether we use the fused path (True for 1/2/4-bit, False for 8-bit)
        self._use_fused = self.w_bit < 8

    def _get_kernel(self, M: int, dtype: torch.dtype):
        key = (M, dtype)
        if key not in self._kernel:
            if self._use_fused:
                self._kernel[key] = FusedBitLinearKernel(
                    M=M, N=self.N_pad, K=self.K_pad,
                    w_bit=self.w_bit, dtype=dtype,
                )
            else:
                # 8-bit: use simple dequant+GEMM (no packing needed)
                self._kernel[key] = BitLinearKernel(
                    M=M, N=self.N_pad, K=self.K_pad,
                    w_bit=8, dtype=dtype,
                )
        return self._kernel[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        if x.dim() > 2:
            x = x.reshape(-1, x.shape[-1])

        # Quantize activation to match MiCo's PTQ forward behaviour.
        x = activation_nquant(x, self.act_q)

        M, K = x.shape
        kernel = self._get_kernel(M, x.dtype)
        if self._use_fused:
            out = kernel(x, self.qw_packed, self.qw_scale, self.bias)
        else:
            out = kernel(x, self.qw_packed, self.qw_scale, self.bias)

        if self._needs_n_slice:
            out = out[:, : self.out_features]

        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], self.out_features)
        return out


class _BitConv2dWrapper(nn.Module):
    """Replaces a ``BitConv2d`` with a fused TileLang im2col + dequant + GEMM.

    At init time: packs weights into compact int8 storage.
    At forward time: NCHW → NHWC, run fused kernel, NHWC → NCHW.
    """

    def __init__(self, module: BitConv2d) -> None:
        super().__init__()
        self.in_channels = module.in_channels
        self.out_channels = module.out_channels
        self.kernel_size = module.kernel_size
        self.stride = module.stride
        self.padding = module.padding
        self.dilation = module.dilation
        self.groups = module.groups
        self.w_bit = int(module.qtype)
        self.act_q = int(module.act_q)

        if module.qw is None:
            module.save_qweight()

        # ---- Permute, pad, and pack weight ----
        qw = module.qw.clone()  # [F, C, KH, KW] (OIHW)
        F, Cg, KH, KW = qw.shape
        # Convert to HWCF layout for TileLang im2col compatibility
        qw = qw.permute(2, 3, 1, 0).contiguous()  # [KH, KW, C, F]
        K_total = Cg * KH * KW
        qw_flat = qw.reshape(K_total, F)  # [K_total, F]
        pf = get_pack_factor(self.w_bit)
        # Pad K to multiple of max(pf * 16, pf) for SIMD alignment
        K_align = max(pf * 16, pf)
        K_pad = ((K_total + K_align - 1) // K_align) * K_align
        if K_pad != K_total:
            qw_flat = torch.nn.functional.pad(qw_flat, (0, 0, 0, K_pad - K_total))
        # pack_weights expects [out_features, in_features] and packs the
        # second dim.  We have [K_pad, F], so pass [F, K_pad] → get [K_pad//pf, F].
        self._qw_packed, self._pack_factor = pack_weights(qw_flat.T.contiguous(), self.w_bit)
        self.register_buffer("qw_packed", self._qw_packed)
        self.register_buffer(
            "qw_scale",
            module.qw_scale.clone().to(torch.float32).reshape(()),
        )
        self.register_buffer(
            "bias",
            module.bias.clone() if module.bias is not None else torch.zeros(F),
        )

        # Fused kernel doesn't support grouped convolutions yet
        self._use_fused = self.w_bit < 8 and self.groups == 1
        self._kernel: dict[tuple, object] = {}

    def _get_kernel(self, N, H, W, dtype):
        key = (N, H, W, dtype)
        if key not in self._kernel:
            C = self.in_channels // self.groups
            F = self.out_channels
            KH, KW = self.kernel_size
            if self._use_fused:
                self._kernel[key] = FusedBitConv2dKernel(
                    N=N, C=C, H=H, W=W, F=F, KH=KH, KW=KW,
                    stride=self.stride[0], padding=self.padding[0],
                    dilation=self.dilation[0],
                    w_bit=self.w_bit, dtype=dtype,
                )
            else:
                self._kernel[key] = BitConv2dKernel(
                    N=N, C=C, H=H, W=W, F=F, KH=KH, KW=KW,
                    stride=self.stride[0], padding=self.padding[0],
                    dilation=self.dilation[0],
                    w_bit=self.w_bit, dtype=dtype,
                    groups=self.groups,
                )
        return self._kernel[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = activation_nquant_2d(x, self.act_q)
        N, C, H, W = x.shape
        x_nhwc = x.permute(0, 2, 3, 1).contiguous()
        kernel = self._get_kernel(N, H, W, x_nhwc.dtype)
        out_nhwc = kernel(x_nhwc, self.qw_packed, self.qw_scale, self.bias)
        return out_nhwc.permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------------------
# MiCoTileGen
# ---------------------------------------------------------------------------


class MiCoTileGen:
    """Compiles a MiCoModel into a TileLang-accelerated inference module.

    Usage::

        model = model_zoo.from_zoo("lenet_mnist")[0]
        model.set_qscheme([[8, 8], [8, 8]])
        model.eval()

        gen = MiCoTileGen()
        tile_module = gen.generate(model)

        output = tile_module(input_tensor)
    """

    def generate(self, model: nn.Module) -> MiCoTileModule:
        """Walk *model* and replace quantized layers with TileLang wrappers.

        The model is deep-copied so the original is not modified. Only
        ``BitLinear`` and ``BitConv2d`` instances are replaced; all other
        layers pass through to PyTorch unchanged.

        Args:
            model: A model with ``set_qscheme`` already applied.

        Returns:
            A ``MiCoTileModule`` wrapping the patched model.
        """
        model = copy.deepcopy(model)
        model.eval()

        # Recursively replace BitLinear / BitConv2d submodules.
        _patch_module(model)

        return MiCoTileModule(model)


# ---------------------------------------------------------------------------
# Internal: recursive module patching
# ---------------------------------------------------------------------------


def _patch_module(module: nn.Module) -> None:
    """Walk *module* children and replace BitLinear/BitConv2d in-place."""
    for name, child in module.named_children():
        if isinstance(child, BitLinear):
            setattr(module, name, _BitLinearWrapper(child))
        elif isinstance(child, BitConv2d):
            setattr(module, name, _BitConv2dWrapper(child))
        else:
            _patch_module(child)  # recurse into containers (Sequential, etc.)
