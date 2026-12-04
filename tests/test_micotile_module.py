"""End-to-end MiCoTile module regression tests."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_MICOTILE_PARENT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _MICOTILE_PARENT.parent if _MICOTILE_PARENT.name == "ext" else _MICOTILE_PARENT
for _p in (str(_REPO_ROOT), str(_MICOTILE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoQLayers import BitConv2d, BitLinear
from MiCoTile import MiCoTileGen
from MiCoTile.MiCoTileGen import _BitConv2dWrapper, _BitLinearWrapper


class TinyQuantModel(nn.Module):
    """Small MiCo-style model with quantized conv and linear layers."""

    def __init__(self, *, w_bit=4, act_q=8):
        super().__init__()
        self.conv = BitConv2d(
            8,
            32,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            qtype=w_bit,
            act_q=act_q,
        )
        self.fc = BitLinear(
            32 * 8 * 8,
            96,
            qtype=w_bit,
            act_q=act_q,
        )

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = F.avg_pool2d(x, kernel_size=2)
        x = torch.flatten(x, 1)
        return self.fc(x)


def _prepare_model(w_bit=4, act_q=8):
    torch.manual_seed(0)
    model = TinyQuantModel(w_bit=w_bit, act_q=act_q)
    model = model.to(dtype=torch.float16)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (BitConv2d, BitLinear)):
                module.weight.normal_(mean=0.0, std=0.2)
                if module.bias is not None:
                    module.bias.normal_(mean=0.0, std=0.1)
                module.save_qweight()
                module.qforward = True
    model.eval()
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_micotile_generated_module_matches_mico_ptq():
    """MiCoTileGen output matches the original MiCo model PTQ output."""
    device = torch.device("cuda")
    dtype = torch.float16
    model = _prepare_model(w_bit=4, act_q=8).to(device)
    x = torch.randn(2, 8, 16, 16, device=device, dtype=dtype)

    ref = model(x)
    tile_model = MiCoTileGen().generate(model, example_input=x)
    out = tile_model(x)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=0.1, atol=0.2)


def test_micotile_generate_deepcopies_and_replaces_supported_layers():
    """Generation leaves the source model intact and patches the copy."""
    model = _prepare_model(w_bit=4, act_q=8)
    tile_model = MiCoTileGen().generate(model)

    assert isinstance(model.conv, BitConv2d)
    assert isinstance(model.fc, BitLinear)
    assert isinstance(tile_model._model.conv, _BitConv2dWrapper)
    assert isinstance(tile_model._model.fc, _BitLinearWrapper)


def test_micotile_operator_summary_reports_fallback_reasons_on_cpu():
    """The benchmark/report path exposes stable selector metadata."""
    model = _prepare_model(w_bit=4, act_q=8).to(dtype=torch.float32)
    for module in model.modules():
        if isinstance(module, (BitConv2d, BitLinear)):
            module.save_qweight()
    x = torch.randn(1, 8, 16, 16, dtype=torch.float32)
    tile_model = MiCoTileGen().generate(model, example_input=x)

    summary = tile_model.operator_summary(x)
    assert len(summary) == 2
    for row in summary:
        decision = row["decision"]
        assert decision["uses_tilelang"] is False
        assert "selected_path" in decision
        assert "reason" in decision

    report = tile_model.benchmark_report(
        x,
        warmup=1,
        rep=1,
        layer_warmup=1,
        layer_rep=1,
    )
    assert report["summary"]["total_wrappers"] == 2
    assert report["summary"]["fallback_wrappers"] == 2
    assert "tilelang" in report
    assert "operators" in report
