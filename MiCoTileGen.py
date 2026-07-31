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
from MiCoMisc import AttentionScore

from .kernels.linear import (
    BitLinearKernel, FusedBitLinearKernel, Int8BitLinearKernel,
    FusedActivationInt8BitLinearKernel, activation_to_int8_cached,
)
from .kernels.conv2d import FusedBitConv2dKernel
from .kernels.flash_attention import FlashAttentionKernel
from .kernels.pack import pack_weights, get_pack_factor
from .MiCoTileModule import MiCoTileModule
from .selector import (
    attention_kernel_decision,
    conv2d_kernel_decision,
    linear_kernel_decision,
)


# ---------------------------------------------------------------------------
# Wrapper modules — drop-in replacements for BitLinear / BitConv2d
# ---------------------------------------------------------------------------


class _BitLinearWrapper(nn.Module):
    """Replaces a ``BitLinear`` with a fused TileLang dequantize-GEMM kernel.

    At init time: quantizes and packs weights into compact int8 storage.
    At forward time: runs fused unpack + dequant + GEMM on GPU.

    Falls back to PyTorch for shapes too small for tensor cores.
    """

    def __init__(
        self,
        module: BitLinear,
        use_int8_gemm: bool = True,
        use_activation_cache: bool = True,
        fuse_activation_quant: bool = False,
    ) -> None:
        super().__init__()
        self.fallback_module = copy.deepcopy(module).eval()
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.w_bit = int(module.qtype)
        self.act_q = int(module.act_q)
        self._use_int8_gemm = use_int8_gemm and self.w_bit >= 8
        self._use_activation_cache = use_activation_cache
        self._fuse_activation_quant = fuse_activation_quant

        # Ensure quantized weights exist
        if module.qw is None:
            module.save_qweight()
        self._needs_raw_weight = self.w_bit == 1 and torch.any(module.qw == 0).item()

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
        # For INT8 GEMM (w_bit >= 8): store as [N, K] raw int8 (no transpose).
        # For fused (w_bit < 8): pack to [K//pf, N] via pack_weights.
        self._qw_raw = qw.round().to(torch.int8)  # [N, K], used by exact PTQ fallback
        self.register_buffer("qw_raw", self._qw_raw)
        if self.w_bit >= 8 or self._needs_raw_weight:
            self._qw_packed = self._qw_raw
            self._pack_factor = 1
        else:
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
            self.register_buffer("bias", torch.zeros(self.N_pad, device=qw.device))

        # Pre-compiled kernels: (M, K, dtype) → callable
        self._compiled: dict[tuple, object] = {}
        self._decisions: dict[tuple, object] = {}
        self._use_fused = self.w_bit < 8 and not self._needs_raw_weight

    # ---- Pre-compilation (called by MiCoTileGen.generate) ----

    def compile_for_shape(
        self,
        M: int,
        K: int,
        dtype: torch.dtype,
        device_type: str = "cuda",
    ) -> None:
        """Create and JIT-compile the kernel for a specific (M, K, dtype)."""
        key = (M, K, dtype, device_type)
        if key in self._compiled:
            return
        decision = linear_kernel_decision(
            M=M,
            N=self.N_pad,
            K=self.K_pad,
            w_bit=self.w_bit,
            act_q=self.act_q,
            use_int8_gemm=self._use_int8_gemm,
            needs_raw_weight=self._needs_raw_weight,
            fuse_activation_quant=self._fuse_activation_quant,
            device_type=device_type,
        )
        if decision.selected_path == "packed_lowbit_tilelang":
            k = FusedBitLinearKernel(M=M, N=self.N_pad, K=self.K_pad,
                                     w_bit=self.w_bit, dtype=dtype)
            if k._can_use_tilelang():
                k._compile()
        elif decision.selected_path == "int8_tensorcore_tilelang":
            k = Int8BitLinearKernel(M=M, N=self.N_pad, K=K,
                                    dtype=dtype)
            if k._can_use_tilelang():
                k._compile()
        elif decision.selected_path == "int8_fused_activation_tilelang":
            k = FusedActivationInt8BitLinearKernel(
                M=M, N=self.N_pad, K=K, dtype=dtype,
            )
            if k._can_use_tilelang():
                k._compile()
        elif decision.uses_tilelang:
            k = BitLinearKernel(M=M, N=self.N_pad, K=K,
                                w_bit=8, dtype=dtype)
            if k._can_use_tilelang():
                k._compile()
        else:
            k = None
        self._compiled[key] = k
        self._decisions[key] = decision

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_x = x
        x = x.contiguous()
        orig_shape = x.shape
        x_for_cache = x
        if x.dim() > 2:
            x = x.reshape(-1, x.shape[-1])

        M, K = x.shape
        key = (M, K, x.dtype, x.device.type)
        if key not in self._compiled:
            self.compile_for_shape(M, K, x.dtype, x.device.type)
        kernel = self._compiled[key]
        decision = self._decisions[key]

        if not decision.uses_tilelang:
            return self.fallback_module(orig_x)

        if decision.selected_path == "int8_tensorcore_tilelang":
            # INT8 Tensor Core path: quantize activation → int8 GEMM → dequant
            x_int8, act_scale = activation_to_int8_cached(
                x_for_cache,
                self.act_q,
                enabled=self._use_activation_cache,
            )
            if x_int8.dim() > 2:
                x_int8 = x_int8.reshape(-1, x_int8.shape[-1])
                act_scale = act_scale.reshape(-1, 1)
            out_int32 = kernel(x_int8, self.qw_raw[:, :K])  # [M, N] int32
            out = (out_int32.float() * act_scale * self.qw_scale).to(x.dtype)
            out = out + self.bias
        elif decision.selected_path == "int8_fused_activation_tilelang":
            out = kernel(x, self.qw_raw[:, :K], self.qw_scale, self.bias)
        elif decision.selected_path == "packed_lowbit_tilelang":
            x = activation_nquant(x, self.act_q)
            out = kernel(x, self.qw_packed, self.qw_scale, self.bias)
        else:
            x = activation_nquant(x, self.act_q)
            out = kernel(x, self.qw_raw[:, :K], self.qw_scale, self.bias)

        if self._needs_n_slice:
            out = out[:, : self.out_features]

        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], self.out_features)
        return out

    def describe(self) -> dict:
        decision = next(iter(self._decisions.values()), None)
        return {
            "type": type(self).__name__,
            "op_type": "linear",
            "in_features": self.in_features,
            "out_features": self.out_features,
            "w_bit": self.w_bit,
            "act_q": self.act_q,
            "uses_int8_gemm": self._use_int8_gemm,
            "uses_activation_cache": self._use_activation_cache,
            "fuses_activation_quant": self._fuse_activation_quant,
            "needs_raw_weight": self._needs_raw_weight,
            "compiled_shapes": [
                [k[0], k[1], str(k[2]), k[3]] for k in self._compiled
            ],
            "decision": decision.to_dict() if decision is not None else None,
        }


class _BitConv2dWrapper(nn.Module):
    """Replaces a ``BitConv2d`` with a fused TileLang im2col + dequant + GEMM.

    Supports grouped convolutions (e.g., depthwise) by packing weights per-group
    and unrolling the group dimension in the forward pass.

    At init time: packs weights into compact int8 storage.
    At forward time: NCHW → NHWC, run fused kernel per group, concatenate, NHWC → NCHW.
    """

    def __init__(self, module: BitConv2d) -> None:
        super().__init__()
        self.fallback_module = copy.deepcopy(module).eval()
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
        self._needs_raw_weight = self.w_bit == 1 and torch.any(module.qw == 0).item()

        G = self.groups
        F_g_raw = self.out_channels // G
        C_g = self.in_channels // G
        KH, KW = self.kernel_size
        K_g = C_g * KH * KW

        # ---- CPU-dequant path: store weight in [K_total, F_total] HWCF layout ----
        # Used when fused kernel is not beneficial (e.g. depthwise conv).
        qw = module.qw.clone()  # [F_total, C_total, KH, KW] OIHW
        self.register_buffer("qw_oihw", qw.round().to(torch.int8))
        # Permute to HWCF: [KH, KW, C_g, F_g] per group, then interleave groups
        qw_4d = qw.reshape(G, F_g_raw, C_g, KH, KW)
        hwcf_parts = []
        for g in range(G):
            w_g = qw_4d[g].permute(2, 3, 1, 0).contiguous()  # [KH, KW, C_g, F_g_raw]
            hwcf_parts.append(w_g.reshape(K_g, F_g_raw))
        self._qw_cpu = torch.cat(hwcf_parts, dim=1)  # [K_g, F_total]
        self.register_buffer("qw_cpu", self._qw_cpu)

        # ---- Fused path: pack weights per group ----
        self._F_g_pad = ((F_g_raw + 31) // 32) * 32
        pf = get_pack_factor(self.w_bit)
        K_align = max(pf * 16, pf)
        K_pad = ((K_g + K_align - 1) // K_align) * K_align
        packed_groups = []
        for g in range(G):
            w_flat = hwcf_parts[g]  # [K_g, F_g_raw]
            if K_pad != K_g:
                w_flat = torch.nn.functional.pad(w_flat, (0, 0, 0, K_pad - K_g))
            if self._F_g_pad != F_g_raw:
                w_flat = torch.nn.functional.pad(w_flat, (0, self._F_g_pad - F_g_raw))
            packed, _ = pack_weights(w_flat.T.contiguous(), self.w_bit)
            packed_groups.append(packed)
        self._qw_packed = torch.stack(packed_groups, dim=0)  # [G, K_pad//pf, F_g_pad]
        self.register_buffer("qw_packed", self._qw_packed)
        self._pack_factor = pf

        self._scale = module.qw_scale.clone().to(torch.float32).reshape(())
        self.register_buffer("qw_scale", self._scale)

        # Bias: store both original (for CPU path) and padded (for fused path)
        F_g_raw = self.out_channels // G
        if module.bias is not None:
            b_raw = module.bias.clone()
        else:
            b_raw = torch.zeros(self.out_channels, device=module.qw.device)
        self._bias_raw = b_raw  # [F_total] — used by CPU-dequant path
        self.register_buffer("bias_raw", self._bias_raw)

        b_pad = b_raw.reshape(G, F_g_raw)
        if self._F_g_pad != F_g_raw:
            b_pad = torch.nn.functional.pad(b_pad, (0, self._F_g_pad - F_g_raw))
        self._bias = b_pad  # [G, F_g_pad] — used by fused path
        self.register_buffer("fused_bias", self._bias)

        # Fused kernel is only beneficial when F_g >= 16 (enough output channels
        # per group for tensor cores).  For very small F_g (e.g. depthwise conv
        # with F_g=1), fall back to CPU-dequant which handles it natively.
        self._use_fused = False
        self._compiled: dict[tuple, object] = {}
        self._decisions: dict[tuple, object] = {}

    # ---- Pre-compilation (called by MiCoTileGen.generate) ----

    def compile_for_shape(
        self,
        N: int,
        H: int,
        W: int,
        dtype: torch.dtype,
        device_type: str = "cuda",
    ) -> None:
        """Create and JIT-compile the kernel for a specific (N, H, W, dtype)."""
        G = self.groups
        C_g = self.in_channels // G
        F_g_raw = self.out_channels // G
        KH, KW = self.kernel_size

        decision = conv2d_kernel_decision(
            N=N,
            C=C_g,
            H=H,
            W=W,
            F=F_g_raw,
            KH=KH,
            KW=KW,
            groups=G,
            w_bit=self.w_bit,
            act_q=self.act_q,
            needs_raw_weight=self._needs_raw_weight,
            device_type=device_type,
        )

        if decision.uses_tilelang:
            key = (N, H, W, dtype, device_type, self._F_g_pad)
            if key in self._compiled:
                return
            k = FusedBitConv2dKernel(
                N=N, C=C_g, H=H, W=W, F=self._F_g_pad, KH=KH, KW=KW,
                stride=self.stride[0], padding=self.padding[0],
                dilation=self.dilation[0],
                w_bit=self.w_bit, dtype=dtype,
            )
            k._compile()
        else:
            key = (N, H, W, dtype, device_type, 0)  # 0 = fallback path marker
            if key in self._compiled:
                return
            k = None
        self._compiled[key] = k
        self._decisions[key] = decision

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_x = x
        x = x.contiguous()
        N, C_in, H, W = x.shape
        G = self.groups
        C_g = self.in_channels // G
        F_g_raw = self.out_channels // G

        probe_decision = conv2d_kernel_decision(
            N=N,
            C=C_g,
            H=H,
            W=W,
            F=F_g_raw,
            KH=self.kernel_size[0],
            KW=self.kernel_size[1],
            groups=G,
            w_bit=self.w_bit,
            act_q=self.act_q,
            needs_raw_weight=self._needs_raw_weight,
            device_type=x.device.type,
        )

        if probe_decision.uses_tilelang:
            x = activation_nquant_2d(x, self.act_q)
            x_nhwc = x.permute(0, 2, 3, 1).contiguous()
            key = (N, H, W, x_nhwc.dtype, x_nhwc.device.type, self._F_g_pad)
            if key not in self._compiled:
                self.compile_for_shape(N, H, W, x_nhwc.dtype, x_nhwc.device.type)
            kernel = self._compiled[key]
            F_g_pad = self._F_g_pad
            needs_slice = F_g_pad != F_g_raw
            outputs = []
            for g in range(G):
                x_g = x_nhwc[:, :, :, g * C_g : (g + 1) * C_g].contiguous()
                out_g = kernel(x_g, self.qw_packed[g], self.qw_scale, self.fused_bias[g])
                if needs_slice:
                    out_g = out_g[:, :, :, :F_g_raw]
                outputs.append(out_g)
            out_nhwc = torch.cat(outputs, dim=-1)
        else:
            key = (N, H, W, x.dtype, x.device.type, 0)
            if key not in self._compiled:
                self.compile_for_shape(N, H, W, x.dtype, x.device.type)
            return self.fallback_module(orig_x)

        return out_nhwc.permute(0, 3, 1, 2).contiguous()

    def describe(self) -> dict:
        decision = next(iter(self._decisions.values()), None)
        return {
            "type": type(self).__name__,
            "op_type": "conv2d",
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "kernel_size": tuple(self.kernel_size),
            "stride": tuple(self.stride),
            "padding": tuple(self.padding),
            "dilation": tuple(self.dilation),
            "groups": self.groups,
            "w_bit": self.w_bit,
            "act_q": self.act_q,
            "needs_raw_weight": self._needs_raw_weight,
            "compiled_shapes": [
                [k[0], k[1], k[2], str(k[3]), k[4], k[5]] for k in self._compiled
            ],
            "decision": decision.to_dict() if decision is not None else None,
        }


# ---------------------------------------------------------------------------
# Attention wrapper — replaces AttentionScore with flash attention
# ---------------------------------------------------------------------------


class _FlashAttentionWrapper(nn.Module):
    """Replaces ``AttentionScore`` with a fused TileLang flash attention kernel.

    Computes: O = softmax(Q @ K^T / sqrt(D)) @ V in a single kernel.

    Input:  Q, K, V  each [B, H, N, D] (bhsd layout)
    Output: [B, N, H, D] (bshd) — matches CCT's expected output.
    """

    def __init__(self, module: AttentionScore) -> None:
        super().__init__()
        self.scale = module.scale
        self._compiled: dict[tuple, FlashAttentionKernel] = {}
        self._pre_compiled: FlashAttentionKernel | None = None

    def compile_for_shape(self, B: int, H: int, N: int, D: int,
                          dtype: torch.dtype) -> None:
        """Pre-compile the kernel for a specific shape (B is dynamic)."""
        key = (H, N, D, dtype)
        if key in self._compiled:
            return
        k = FlashAttentionKernel(B=B, H=H, N=N, D=D, dtype=dtype)
        k._compile()
        self._compiled[key] = k
        self._pre_compiled = k
        self._decision = attention_kernel_decision(B=B, H=H, N=N, D=D)

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                v: torch.Tensor) -> torch.Tensor:
        """Run flash attention.

        Args:
            q, k, v: Tensors of shape ``[B, H, N, D]``.

        Returns:
            Output tensor of shape ``[B, N, H, D]``.
        """
        B, H, N, D = q.shape
        # Cache key by (H, N, D) — batch is dynamic.
        key = (H, N, D, q.dtype)

        if self._pre_compiled is not None:
            kernel = self._pre_compiled
        elif key in self._compiled:
            kernel = self._compiled[key]
        else:
            kernel = FlashAttentionKernel(B=B, H=H, N=N, D=D, dtype=q.dtype)
            kernel._compile()
            self._compiled[key] = kernel
            self._decision = attention_kernel_decision(B=B, H=H, N=N, D=D)

        # Kernel expects fp16; CCT model uses fp32 by default.
        # Convert to fp16 for kernel, then cast output back to match input.
        in_dtype = q.dtype
        q_f16, k_f16, v_f16 = q.half(), k.half(), v.half()
        out = kernel(q_f16, k_f16, v_f16)  # [B, N, H, D] fp16
        return out.to(in_dtype)

    def describe(self) -> dict:
        decision = getattr(self, "_decision", None)
        return {
            "type": type(self).__name__,
            "op_type": "attention",
            "compiled_shapes": [
                [k[0], k[1], k[2], str(k[3])] for k in self._compiled
            ],
            "decision": decision.to_dict() if decision is not None else None,
        }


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

    def generate(self, model: nn.Module,
                 example_input: torch.Tensor | None = None,
                 use_int8_gemm: bool = True,
                 use_activation_cache: bool = True,
                 fuse_activation_quant: bool = False,
                 elide_fallback_wrappers: bool = True) -> MiCoTileModule:
        """Walk *model* and replace quantized layers with TileLang wrappers.

        The model is deep-copied so the original is not modified. Only
        ``BitLinear`` and ``BitConv2d`` instances are replaced; all other
        layers pass through to PyTorch unchanged.

        If *example_input* is provided, kernels are JIT-compiled eagerly
        so that the first ``forward()`` call has zero compilation overhead.

        Args:
            model: A model with ``set_qscheme`` already applied.
            example_input: Optional example input tensor for eager compilation.
            use_int8_gemm: Use INT8 Tensor Core GEMM for 8-bit Linear
                (True) or fall back to dequant-in-SMEM fp16 GEMM (False).
            use_activation_cache: Reuse activation int8 quantization for
                repeated projections on the same live tensor, such as CCT q/k/v.
            fuse_activation_quant: Fuse q8 activation quantization into the
                TileLang INT8 linear kernel. Experimental; only affects
                w_bit=8/act_q>=8 Linear paths selected for INT8 Tensor Cores.
            elide_fallback_wrappers: If an eager shape-specific selector
                decision says a wrapper would only use the original MiCo path,
                replace it with that original module and keep the decision in
                the benchmark report.

        Returns:
            A ``MiCoTileModule`` wrapping the patched model.
        """
        model = copy.deepcopy(model)
        model.eval()

        # Recursively replace BitLinear / BitConv2d submodules.
        _patch_module(
            model,
            use_int8_gemm=use_int8_gemm,
            use_activation_cache=use_activation_cache,
            fuse_activation_quant=fuse_activation_quant,
        )

        # Eagerly compile all kernels using the example input shape
        disabled_operators: list[dict] = []
        if example_input is not None:
            _pre_compile_wrappers(model, example_input)
            if elide_fallback_wrappers:
                disabled_operators = _elide_fallback_wrappers(model)

        return MiCoTileModule(model, disabled_operators=disabled_operators)


# ---------------------------------------------------------------------------
# Internal: recursive module patching
# ---------------------------------------------------------------------------


def _patch_module(
    module: nn.Module,
    use_int8_gemm: bool = True,
    use_activation_cache: bool = True,
    fuse_activation_quant: bool = False,
) -> None:
    """Walk *module* children and replace quantized/attention layers in-place."""
    for name, child in module.named_children():
        if isinstance(child, BitLinear):
            setattr(
                module,
                name,
                _BitLinearWrapper(
                    child,
                    use_int8_gemm=use_int8_gemm,
                    use_activation_cache=use_activation_cache,
                    fuse_activation_quant=fuse_activation_quant,
                ),
            )
        elif isinstance(child, BitConv2d):
            setattr(module, name, _BitConv2dWrapper(child))
        elif isinstance(child, AttentionScore) and not isinstance(
            child, _FlashAttentionWrapper
        ):
            setattr(module, name, _FlashAttentionWrapper(child))
        else:
            _patch_module(
                child,
                use_int8_gemm=use_int8_gemm,
                use_activation_cache=use_activation_cache,
                fuse_activation_quant=fuse_activation_quant,
            )


def _pre_compile_wrappers(model: nn.Module, example_input: torch.Tensor) -> None:
    """Run a dry forward pass to capture shapes, then pre-compile all wrappers."""
    # Collect intermediate inputs for each wrapper via forward hooks
    wrapper_inputs: dict[int, torch.Tensor] = {}

    def _make_hook(wid: int):
        def _hook(_module, inp, _out):
            wrapper_inputs[wid] = inp[0].detach()
        return _hook

    hooks = []
    wid = 0
    for _, module in model.named_modules():
        if isinstance(module, (_BitLinearWrapper, _BitConv2dWrapper,
                               _FlashAttentionWrapper)):
            hooks.append(module.register_forward_hook(_make_hook(wid)))
            wid += 1

    # Dry run
    with torch.no_grad():
        _ = model(example_input)

    for hook in hooks:
        hook.remove()

    # Compile each wrapper with its captured input
    wid = 0
    for _, module in model.named_modules():
        if isinstance(module, _BitLinearWrapper):
            inp = wrapper_inputs[wid]
            if inp.dim() > 2:
                inp = inp.reshape(-1, inp.shape[-1])
            M, K = inp.shape
            module.compile_for_shape(M, K, inp.dtype, inp.device.type)
            wid += 1
        elif isinstance(module, _BitConv2dWrapper):
            inp = wrapper_inputs[wid]
            N, _, H, W = inp.shape  # NCHW
            module.compile_for_shape(N, H, W, inp.dtype, inp.device.type)
            wid += 1
        elif isinstance(module, _FlashAttentionWrapper):
            # The hook captured q (first arg to forward).
            q = wrapper_inputs[wid]
            B, H, N, D = q.shape
            module.compile_for_shape(B, H, N, D, q.dtype)
            wid += 1


def _elide_fallback_wrappers(model: nn.Module, prefix: str = "") -> list[dict]:
    """Replace wrappers that selected only fallback paths with original modules."""
    disabled: list[dict] = []
    wrapper_types = (_BitLinearWrapper, _BitConv2dWrapper)

    for name, child in list(model.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, wrapper_types):
            decisions = list(getattr(child, "_decisions", {}).values())
            if decisions and all(not d.uses_tilelang for d in decisions):
                row = child.describe()
                row["name"] = full_name
                row["elided"] = True
                disabled.append(row)
                setattr(model, name, child.fallback_module)
                continue
        disabled.extend(_elide_fallback_wrappers(child, full_name))

    return disabled
