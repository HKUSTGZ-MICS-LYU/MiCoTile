"""Regression tests for MiCoTile flash attention."""

import math
import sys

import pytest
import torch

sys.path.insert(0, ".")

from MiCoMisc import AttentionScore
from MiCoTile.MiCoTileGen import _FlashAttentionWrapper
from MiCoTile.kernels.flash_attention import FlashAttentionKernel


def _make_qkv(batch, heads, seq_len, dim, *, dtype, device):
    torch.manual_seed(0)
    q = torch.randn(batch, heads, seq_len, dim, device=device, dtype=dtype)
    k = torch.randn(batch, heads, seq_len, dim, device=device, dtype=dtype)
    v = torch.randn(batch, heads, seq_len, dim, device=device, dtype=dtype)
    return q, k, v


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("shape", [(2, 2, 64, 32), (1, 1, 80, 32)])
def test_flash_attention_wrapper_matches_attention_score(shape):
    """Flash wrapper matches MiCo AttentionScore and preserves bshd layout."""
    batch, heads, seq_len, dim = shape
    device = torch.device("cuda")
    q, k, v = _make_qkv(
        batch,
        heads,
        seq_len,
        dim,
        dtype=torch.float32,
        device=device,
    )
    ref_module = AttentionScore(scale=math.sqrt(dim)).eval()
    wrapper = _FlashAttentionWrapper(ref_module).to(device).eval()

    ref = ref_module(q, k, v)
    out = wrapper(q, k, v)

    assert out.shape == (batch, seq_len, heads, dim)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=0.05, atol=0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_flash_attention_kernel_matches_attention_score_half():
    """The lower-level kernel matches MiCo attention for fp16 inputs."""
    batch, heads, seq_len, dim = 2, 2, 64, 32
    device = torch.device("cuda")
    q, k, v = _make_qkv(
        batch,
        heads,
        seq_len,
        dim,
        dtype=torch.float16,
        device=device,
    )
    ref = AttentionScore(scale=math.sqrt(dim)).to(device).eval()(q, k, v)
    out = FlashAttentionKernel(
        B=batch,
        H=heads,
        N=seq_len,
        D=dim,
        dtype=torch.float16,
    )(q, k, v)

    assert out.shape == ref.shape
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=0.05, atol=0.1)

