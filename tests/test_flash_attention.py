"""Regression tests for MiCoTile flash attention."""

import math
import sys
from pathlib import Path

import pytest
import torch

_MICOTILE_PARENT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _MICOTILE_PARENT.parent if _MICOTILE_PARENT.name == "ext" else _MICOTILE_PARENT
for _p in (str(_REPO_ROOT), str(_MICOTILE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoMisc import AttentionScore
from MiCoTile.MiCoTileGen import _FlashAttentionWrapper
from MiCoTile.MiCoTileModule import MiCoTileModule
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_benchmark_layers_handles_flash_attention_multi_input():
    """Per-layer benchmarking records and replays q/k/v inputs."""
    batch, heads, seq_len, dim = 1, 1, 64, 32
    device = torch.device("cuda")

    class TinyAttentionModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _FlashAttentionWrapper(AttentionScore(scale=math.sqrt(dim)))

        def forward(self, q, k, v):
            return self.attn(q, k, v)

    q, k, v = _make_qkv(
        batch,
        heads,
        seq_len,
        dim,
        dtype=torch.float32,
        device=device,
    )
    module = MiCoTileModule(TinyAttentionModule().to(device).eval())
    stats = module.benchmark_layers((q, k, v), warmup=1, rep=1)
    assert len(stats) == 1
    assert stats[0]["type"] == "_FlashAttentionWrapper"
    assert stats[0]["latency_ms"] >= 0.0
