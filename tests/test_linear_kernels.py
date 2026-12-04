"""Regression tests for MiCoTile linear kernels and wrappers."""

import copy
import sys
from pathlib import Path

import pytest
import torch

_MICOTILE_PARENT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _MICOTILE_PARENT.parent if _MICOTILE_PARENT.name == "ext" else _MICOTILE_PARENT
for _p in (str(_REPO_ROOT), str(_MICOTILE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoQLayers import BitLinear
from MiCoTile.MiCoTileGen import _BitLinearWrapper
from MiCoTile.kernels.linear import (
    activation_to_int8,
    activation_to_int8_cached,
    clear_activation_int8_cache,
    get_activation_int8_cache_stats,
)
from MiCoTile.kernels.pack import get_pack_factor, pack_weights


def _tol(w_bit):
    if w_bit <= 2:
        return 0.2, 0.5
    if w_bit == 4:
        return 0.1, 0.2
    return 0.05, 0.1


def _make_bitlinear(in_features, out_features, *, w_bit, act_q, bias=True):
    torch.manual_seed(0)
    layer = BitLinear(
        in_features,
        out_features,
        bias=bias,
        qtype=w_bit,
        act_q=act_q,
    )
    layer = layer.to(dtype=torch.float16)
    with torch.no_grad():
        layer.weight.normal_(mean=0.0, std=0.2)
        if layer.bias is not None:
            layer.bias.normal_(mean=0.0, std=0.1)
    layer.save_qweight()
    layer.qforward = True
    layer.eval()
    return layer


def _assert_wrapper_matches_mico(layer, x, *, use_int8_gemm, rtol, atol):
    ref_layer = copy.deepcopy(layer).to(x.device).eval()
    wrapper = _BitLinearWrapper(
        copy.deepcopy(layer),
        use_int8_gemm=use_int8_gemm,
    ).to(x.device).eval()
    ref = ref_layer(x)
    out = wrapper(x)
    assert out.shape == ref.shape
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def _assert_wrapper_matches_mico_with_options(
    layer,
    x,
    *,
    use_int8_gemm,
    use_activation_cache=True,
    fuse_activation_quant=False,
    rtol,
    atol,
):
    ref_layer = copy.deepcopy(layer).to(x.device).eval()
    wrapper = _BitLinearWrapper(
        copy.deepcopy(layer),
        use_int8_gemm=use_int8_gemm,
        use_activation_cache=use_activation_cache,
        fuse_activation_quant=fuse_activation_quant,
    ).to(x.device).eval()
    ref = ref_layer(x)
    out = wrapper(x)
    assert out.shape == ref.shape
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("w_bit", [1, 2, 4, 8])
@pytest.mark.parametrize("act_q", [2, 8])
def test_bitlinear_wrapper_matches_mico_ptq(w_bit, act_q):
    """MiCoTile BitLinear wrapper matches MiCo's qforward output."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitlinear(128, 96, w_bit=w_bit, act_q=act_q)
    x = torch.randn(64, 128, device=device, dtype=dtype)
    rtol, atol = _tol(w_bit)
    _assert_wrapper_matches_mico(
        layer,
        x,
        use_int8_gemm=(w_bit == 8),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_bitlinear_wrapper_preserves_batched_input_shape():
    """Rank >2 inputs are flattened for GEMM and restored like nn.Linear."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitlinear(96, 80, w_bit=4, act_q=8)
    x = torch.randn(4, 16, 96, device=device, dtype=dtype)
    _assert_wrapper_matches_mico(
        layer,
        x,
        use_int8_gemm=False,
        rtol=0.1,
        atol=0.2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_bitlinear_8bit_dequant_fallback_matches_mico_ptq():
    """The non-INT8 8-bit path uses dequant-in-SMEM/PyTorch fallback semantics."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitlinear(48, 19, w_bit=8, act_q=8)
    x = torch.randn(17, 48, device=device, dtype=dtype)
    _assert_wrapper_matches_mico(
        layer,
        x,
        use_int8_gemm=False,
        rtol=0.05,
        atol=0.1,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_bitlinear_fused_activation_int8_matches_mico_ptq():
    """Fused q8 activation quant + INT8 GEMM preserves MiCo PTQ output."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitlinear(256, 128, w_bit=8, act_q=8)
    x = torch.randn(2, 64, 256, device=device, dtype=dtype)
    _assert_wrapper_matches_mico_with_options(
        layer,
        x,
        use_int8_gemm=True,
        use_activation_cache=False,
        fuse_activation_quant=True,
        rtol=0.05,
        atol=0.12,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_bitlinear_lowbit_fallback_slices_padded_k_dimension():
    """Small-M low-bit fallback uses raw qweight with the real input K."""
    dtype = torch.float16
    device = torch.device("cuda")
    layer = _make_bitlinear(400, 64, w_bit=4, act_q=8)
    x = torch.randn(32, 400, device=device, dtype=dtype)
    _assert_wrapper_matches_mico(
        layer,
        x,
        use_int8_gemm=False,
        rtol=0.1,
        atol=0.2,
    )


@pytest.mark.parametrize("qbit", [1, 2, 4, 8])
def test_activation_to_int8_quantizes_expected_shape(qbit):
    """The INT8 activation helper keeps one dequant scale per last-dim row."""
    x = torch.tensor(
        [[-1.0, -0.25, 0.0, 0.5], [0.0, 0.25, -0.5, 1.0]],
        dtype=torch.float32,
    )
    x_int, inv_scale = activation_to_int8(x, qbit)
    assert x_int.dtype == torch.int8
    assert x_int.shape == x.shape
    assert inv_scale.shape == (2, 1)
    assert torch.isfinite(inv_scale).all()


def test_activation_to_int8_cached_reuses_identical_live_tensor():
    """CCT q/k/v projections can share activation quantization safely."""
    clear_activation_int8_cache(reset_stats=True)
    x = torch.randn(4, 16)

    x_int0, scale0 = activation_to_int8_cached(x, 8)
    x_int1, scale1 = activation_to_int8_cached(x, 8)
    stats = get_activation_int8_cache_stats()
    assert stats["misses"] == 1
    assert stats["hits"] == 1
    assert x_int0 is x_int1
    assert scale0 is scale1

    x.add_(1.0)
    x_int2, _ = activation_to_int8_cached(x, 8)
    stats = get_activation_int8_cache_stats()
    assert stats["misses"] == 2
    assert x_int2 is not x_int0


@pytest.mark.parametrize("w_bit", [1, 2, 4, 8])
def test_linear_pack_weights_layout(w_bit):
    """Packed linear weights use TileLang's [K / pack_factor, N] layout."""
    torch.manual_seed(0)
    n, k = 7, 32
    qw = torch.randint(-2, 2, (n, k), dtype=torch.int8)
    packed, pf = pack_weights(qw, w_bit)
    assert pf == get_pack_factor(w_bit)
    assert packed.dtype == torch.int8
    assert packed.shape == (k // pf, n)
