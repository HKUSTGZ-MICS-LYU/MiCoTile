"""Regression tests for MiCoTile conv2d kernels and wrappers.

The primary reference is MiCo's own ``BitConv2d`` PTQ forward path.  Lower
level kernel/layout checks are kept as smoke tests so packing regressions fail
close to their source.
"""

import pytest
import torch
import sys
import copy
from pathlib import Path

_MICOTILE_PARENT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _MICOTILE_PARENT.parent if _MICOTILE_PARENT.name == "ext" else _MICOTILE_PARENT
for _p in (str(_REPO_ROOT), str(_MICOTILE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoQLayers import BitConv2d, weight_quant
from MiCoTile.MiCoTileGen import _BitConv2dWrapper
from MiCoTile.kernels.conv2d import BitConv2dKernel, FusedBitConv2dKernel
from MiCoTile.kernels.pack import pack_weights, get_pack_factor


def _tol(w_bit):
    if w_bit <= 2:
        return 0.2, 0.5
    if w_bit == 4:
        return 0.1, 0.2
    return 0.05, 0.1


def _ref_conv2d(x_nhwc, w_hwcf, scale, bias, stride, padding, dilation):
    """PyTorch reference: NHWC input, HWCF quant weight → NHWC output."""
    x_nchw = x_nhwc.permute(0, 3, 1, 2)
    # Dequantize: qw is int-like float32.  Move to input device and dtype.
    w_oihw = (w_hwcf.float() * scale).permute(3, 2, 0, 1)
    w_oihw = w_oihw.to(device=x_nchw.device, dtype=x_nchw.dtype)
    out = torch.nn.functional.conv2d(x_nchw, w_oihw, bias, stride, padding, dilation)
    return out.permute(0, 2, 3, 1)


def _make_conv_params():
    """Return a set of conv parameters for testing."""
    return dict(N=4, C=3, H=32, W=32, F=16, KH=3, KW=3, stride=1, padding=1, dilation=1)


def _make_bitconv(in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                  groups=1, w_bit=4, act_q=8, bias=True):
    torch.manual_seed(0)
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    layer = BitConv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        groups=groups,
        bias=bias,
        qtype=w_bit,
        act_q=act_q,
    )
    layer = layer.to(dtype=torch.float16)
    with torch.no_grad():
        layer.weight.normal_(mean=0.0, std=0.25)
        if layer.bias is not None:
            layer.bias.normal_(mean=0.0, std=0.1)
    layer.save_qweight()
    layer.qforward = True
    layer.eval()
    return layer


def _assert_wrapper_matches_mico(layer, x, *, rtol, atol):
    ref_layer = copy.deepcopy(layer).to(x.device).eval()
    wrapper = _BitConv2dWrapper(copy.deepcopy(layer)).to(x.device).eval()
    ref = ref_layer(x)
    out = wrapper(x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Tests: CPU-dequant (baseline)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("w_bit", [8])
def test_conv_cpu_dequant(w_bit):
    """CPU-dequant conv matches PyTorch reference."""
    p = _make_conv_params()
    dtype = torch.float16
    device = torch.device("cuda")

    w = torch.randn(p["F"], p["C"], p["KH"], p["KW"])
    qw, scale = weight_quant(w, w_bit)
    # HWCF layout
    qw_hwcf = qw.permute(2, 3, 1, 0).contiguous()
    qw_flat = qw_hwcf.reshape(p["C"] * p["KH"] * p["KW"], p["F"])
    # Pad K to multiple of 16 for SIMD alignment (matching wrapper behaviour)
    K_pad = ((qw_flat.shape[0] + 15) // 16) * 16
    if K_pad != qw_flat.shape[0]:
        qw_flat = torch.nn.functional.pad(qw_flat, (0, 0, 0, K_pad - qw_flat.shape[0]))
    x = torch.randn(p["N"], p["H"], p["W"], p["C"], device=device, dtype=dtype)
    qw_flat = qw_flat.to(device)
    s = torch.tensor([scale], device=device, dtype=torch.float32)
    bias = torch.randn(p["F"], device=device, dtype=dtype)

    ref = _ref_conv2d(x, qw_hwcf.to(device), scale, bias,
                      p["stride"], p["padding"], p["dilation"])
    k = BitConv2dKernel(**p, w_bit=w_bit, dtype=dtype)
    out = k(x, qw_flat, s, bias)
    torch.testing.assert_close(out, ref, rtol=0.05, atol=0.1)


# ---------------------------------------------------------------------------
# Tests: Fused kernels
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("w_bit", [8, 4, 2])
def test_fused_conv_vs_pytorch(w_bit):
    """Fused im2col+dequant+GEMM matches PyTorch reference."""
    p = _make_conv_params()
    dtype = torch.float16
    device = torch.device("cuda")

    w = torch.randn(p["F"], p["C"], p["KH"], p["KW"])
    qw, scale = weight_quant(w, w_bit)
    qw_hwcf = qw.permute(2, 3, 1, 0).contiguous()  # [KH, KW, C, F]
    qw_flat = qw_hwcf.reshape(p["C"] * p["KH"] * p["KW"], p["F"])
    pf = get_pack_factor(w_bit)
    K_pad = ((qw_flat.shape[0] + pf * 16 - 1) // (pf * 16)) * pf * 16
    if K_pad != qw_flat.shape[0]:
        qw_flat = torch.nn.functional.pad(qw_flat, (0, 0, 0, K_pad - qw_flat.shape[0]))
    # pack_weights expects [out_features, K].  Pass [F, K_pad] to get [K_pad//pf, F].
    qw_packed, _ = pack_weights(qw_flat.T.contiguous(), w_bit)

    x = torch.randn(p["N"], p["H"], p["W"], p["C"], device=device, dtype=dtype)
    qw_packed = qw_packed.to(device)
    s = torch.tensor([scale], device=device, dtype=torch.float32)
    bias = torch.randn(p["F"], device=device, dtype=dtype)

    ref = _ref_conv2d(
        x, qw_hwcf.reshape(p["KH"], p["KW"], p["C"], p["F"]), scale, bias,
        p["stride"], p["padding"], p["dilation"],
    )
    k = FusedBitConv2dKernel(**p, w_bit=w_bit, dtype=dtype)
    out = k(x, qw_packed, s, bias)

    rtol, atol = _tol(w_bit)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("w_bit", [1, 2, 4, 8])
@pytest.mark.parametrize("act_q", [2, 8])
def test_bitconv2d_wrapper_matches_mico_ptq(w_bit, act_q):
    """MiCoTile BitConv2d wrapper matches MiCo's qforward output."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitconv(8, 32, kernel_size=3, stride=1, padding=1,
                          w_bit=w_bit, act_q=act_q)
    x = torch.randn(2, 8, 16, 16, device=device, dtype=dtype)
    rtol, atol = _tol(w_bit)
    _assert_wrapper_matches_mico(layer, x, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_bitconv2d_wrapper_matches_mico_stride_padding():
    """Non-default stride/padding follows MiCo Conv2d PTQ semantics."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitconv(8, 32, kernel_size=3, stride=2, padding=0,
                          w_bit=4, act_q=8)
    x = torch.randn(2, 8, 17, 17, device=device, dtype=dtype)
    _assert_wrapper_matches_mico(layer, x, rtol=0.1, atol=0.2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("w_bit", [2, 4])
def test_grouped_bitconv2d_wrapper_matches_mico_ptq(w_bit):
    """Grouped conv uses per-group packing and concatenates in MiCo order."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitconv(8, 32, kernel_size=3, stride=1, padding=1,
                          groups=2, w_bit=w_bit, act_q=8)
    x = torch.randn(2, 8, 16, 16, device=device, dtype=dtype)
    rtol, atol = _tol(w_bit)
    _assert_wrapper_matches_mico(layer, x, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("w_bit", [1, 4, 8])
def test_depthwise_bitconv2d_wrapper_matches_mico_ptq(w_bit):
    """Depthwise conv takes the CPU-dequant fallback and preserves groups."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitconv(8, 8, kernel_size=3, stride=1, padding=1,
                          groups=8, w_bit=w_bit, act_q=8)
    x = torch.randn(2, 8, 16, 16, device=device, dtype=dtype)
    rtol, atol = _tol(w_bit)
    _assert_wrapper_matches_mico(layer, x, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Tests: Packing roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("w_bit", [8, 4, 2, 1])
def test_conv_packing_roundtrip(w_bit):
    """Pack layout has the expected transposed shape and compact dtype."""
    w = torch.randn(16, 3, 3, 3)
    qw, scale = weight_quant(w, w_bit)
    qw_hwcf = qw.permute(2, 3, 1, 0).contiguous()
    qw_flat = qw_hwcf.reshape(27, 16)

    pf = get_pack_factor(w_bit)
    K_pad = ((27 + pf * 16 - 1) // (pf * 16)) * pf * 16
    if K_pad != 27:
        qw_flat = torch.nn.functional.pad(qw_flat, (0, 0, 0, K_pad - 27))

    packed, _ = pack_weights(qw_flat.T.contiguous(), w_bit)
    assert packed.shape[0] == K_pad // pf
    assert packed.shape[1] == 16
    assert packed.dtype == torch.int8


# ---------------------------------------------------------------------------
# Tests: Benchmark
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("w_bit", [8, 4])
def test_benchmark_fused_conv(w_bit):
    """Benchmark fused conv vs PyTorch reference."""
    p = dict(N=4, C=64, H=56, W=56, F=64, KH=3, KW=3, stride=1, padding=1, dilation=1)
    dtype = torch.float16
    device = torch.device("cuda")

    w = torch.randn(p["F"], p["C"], p["KH"], p["KW"])
    qw, scale = weight_quant(w, w_bit)
    qw_hwcf = qw.permute(2, 3, 1, 0).contiguous()
    qw_flat = qw_hwcf.reshape(p["C"] * p["KH"] * p["KW"], p["F"])
    pf = get_pack_factor(w_bit)
    K_pad = ((qw_flat.shape[0] + pf * 16 - 1) // (pf * 16)) * pf * 16
    if K_pad != qw_flat.shape[0]:
        qw_flat = torch.nn.functional.pad(qw_flat, (0, 0, 0, K_pad - qw_flat.shape[0]))
    # pack_weights expects [out_features, K].  Pass [F, K_pad] to get [K_pad//pf, F].
    qw_packed, _ = pack_weights(qw_flat.T.contiguous(), w_bit)

    x = torch.randn(p["N"], p["H"], p["W"], p["C"], device=device, dtype=dtype)
    qw_packed = qw_packed.to(device)
    s = torch.tensor([scale], device=device, dtype=torch.float32)
    bias = torch.randn(p["F"], device=device, dtype=dtype)

    # Warmup
    k = FusedBitConv2dKernel(**p, w_bit=w_bit, dtype=dtype)
    for _ in range(10):
        k(x, qw_packed, s, bias)

    # Benchmark
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(50):
        start.record()
        k(x, qw_packed, s, bias)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    tl_ms = sum(times) / len(times)

    # PyTorch
    w_deq = (qw_flat[: p["C"] * p["KH"] * p["KW"]].float() * scale).to(dtype).to(device)
    w_4d = w_deq.reshape(p["KH"], p["KW"], p["C"], p["F"]).permute(3, 2, 0, 1)

    def torch_fn():
        return _ref_conv2d(x, qw_hwcf.reshape(p["KH"], p["KW"], p["C"], p["F"]),
                           scale, bias, p["stride"], p["padding"], p["dilation"])

    for _ in range(10):
        torch_fn()
    torch_times = []
    for _ in range(50):
        start.record()
        torch_fn()
        end.record()
        torch.cuda.synchronize()
        torch_times.append(start.elapsed_time(end))
    torch_ms = sum(torch_times) / len(torch_times)

    speedup = torch_ms / tl_ms
    print(f"\n  [{p['C']}x{p['H']}x{p['W']}→{p['F']} @{p['KH']}x{p['KW']}] "
          f"w{w_bit}b: PyTorch={torch_ms:.4f}ms TileLang={tl_ms:.4f}ms speedup={speedup:.2f}×")
    assert speedup > 0.05
