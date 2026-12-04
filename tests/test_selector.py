"""Regression tests for MiCoTile kernel selection metadata."""

import sys
from pathlib import Path

_MICOTILE_PARENT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _MICOTILE_PARENT.parent if _MICOTILE_PARENT.name == "ext" else _MICOTILE_PARENT
for _p in (str(_REPO_ROOT), str(_MICOTILE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoTile.selector import conv2d_kernel_decision, linear_kernel_decision


def test_linear_selector_uses_cpu_fallback_on_non_cuda():
    decision = linear_kernel_decision(
        M=128,
        N=128,
        K=128,
        w_bit=4,
        act_q=8,
        use_int8_gemm=True,
        needs_raw_weight=False,
        device_type="cpu",
    )
    assert decision.uses_tilelang is False
    assert decision.selected_path == "torch_dequant_cpu"


def test_linear_selector_keeps_exact_zero_1bit_raw_path():
    decision = linear_kernel_decision(
        M=128,
        N=128,
        K=128,
        w_bit=1,
        act_q=8,
        use_int8_gemm=True,
        needs_raw_weight=True,
        device_type="cuda",
    )
    assert decision.selected_path == "raw_dequant_tilelang"
    assert "exact zeros" in decision.reason


def test_linear_selector_can_choose_fused_activation_int8_path():
    decision = linear_kernel_decision(
        M=128,
        N=256,
        K=256,
        w_bit=8,
        act_q=8,
        use_int8_gemm=True,
        needs_raw_weight=False,
        fuse_activation_quant=True,
        device_type="cuda",
    )
    assert decision.uses_tilelang is True
    assert decision.selected_path == "int8_fused_activation_tilelang"


def test_conv_selector_disables_grouped_fused_launch_loop():
    decision = conv2d_kernel_decision(
        N=4,
        C=4,
        H=32,
        W=32,
        F=16,
        KH=3,
        KW=3,
        groups=2,
        w_bit=4,
        act_q=8,
        needs_raw_weight=False,
        device_type="cuda",
    )
    assert decision.uses_tilelang is False
    assert decision.selected_path == "torch_grouped_conv2d_dequant"
