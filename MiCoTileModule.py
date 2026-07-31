"""MiCoTileModule — a TileLang-accelerated inference module.

Wraps a MiCoModel whose ``BitLinear`` / ``BitConv2d`` layers have been
replaced with TileLang kernel wrappers. Provides ``forward()``, a
CUDA-event-based ``benchmark()``, and standard ``nn.Module`` APIs.
"""

import time
from typing import Any

import torch
import torch.nn as nn

from .kernels.linear import (
    clear_activation_int8_cache,
    get_activation_int8_cache_stats,
)


class MiCoTileModule(nn.Module):
    """A model with quantized linear/conv layers accelerated by TileLang.

    Created by ``MiCoTileGen.generate(model)``. Call ``.forward(x)`` to run
    inference; call ``.benchmark(x, warmup=50, rep=200)`` to measure latency.

    Args:
        model: The patched model (BitLinear/BitConv2d replaced with wrappers).
    """

    def __init__(
        self,
        model: nn.Module,
        disabled_operators: list[dict] | None = None,
    ) -> None:
        super().__init__()
        self._model = model
        self._disabled_operators = disabled_operators or []

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> Any:
        """Run the model forward pass.

        Args:
            x: Input tensor (batch on device).

        Returns:
            Model output.
        """
        return self._model(x)

    # ------------------------------------------------------------------
    # Benchmark
    # ------------------------------------------------------------------

    @torch.no_grad()
    def benchmark(
        self,
        x: torch.Tensor,
        warmup: int = 50,
        rep: int = 200,
    ) -> dict:
        """Profile the end-to-end forward pass.

        Uses CUDA events for GPU-side timing. Falls back to ``time.time()``
        on CPU.

        Args:
            x: Example input tensor.
            warmup: Number of warmup iterations.
            rep: Number of measurement iterations.

        Returns:
            Dict with ``"latency_ms"`` (mean), ``"std_ms"``, ``"min_ms"``,
            ``"max_ms"``.
        """
        self.eval()
        device = x.device

        # Warmup
        for _ in range(warmup):
            self._model(x)

        if device.type == "cuda":
            return self._benchmark_cuda(x, rep)
        else:
            return self._benchmark_cpu(x, rep)

    def _benchmark_cuda(self, x: torch.Tensor, rep: int) -> dict:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        timings: list[float] = []

        for _ in range(rep):
            start.record()
            _ = self._model(x)
            end.record()
            torch.cuda.synchronize()
            timings.append(start.elapsed_time(end))

        return _summarize_timings(timings)

    def _benchmark_cpu(self, x: torch.Tensor, rep: int) -> dict:
        timings: list[float] = []
        for _ in range(rep):
            t0 = time.perf_counter()
            _ = self._model(x)
            timings.append((time.perf_counter() - t0) * 1000.0)
        return _summarize_timings(timings)

    # ------------------------------------------------------------------
    # Per-layer benchmark (identify bottlenecks)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def benchmark_layers(
        self,
        x: torch.Tensor,
        warmup: int = 25,
        rep: int = 100,
    ) -> list[dict]:
        """Profile each BitLinear/BitConv2d layer individually.

        Runs a forward pass first to collect the correct input tensor for
        each wrapper, then benchmarks each with its actual input shape.

        Returns a list of ``{"name": str, "type": str, "latency_ms": float}``
        dicts sorted by latency descending.
        """
        self.eval()
        model_inputs = _as_input_tuple(x)
        # Collect input tensors for each wrapper by running a dry forward pass.
        wrapper_inputs: dict[str, tuple] = {}
        hooks = []

        def _make_hook(name: str):
            def _hook(module, inp, _out):
                wrapper_inputs[name] = tuple(inp)
            return _hook

        for name, module in self._model.named_modules():
            if isinstance(module, _get_wrapper_types()):
                hooks.append(module.register_forward_hook(_make_hook(name)))

        # Dry run to capture inputs
        _ = self._model(*model_inputs)

        for hook in hooks:
            hook.remove()

        # Benchmark each wrapper with its actual input
        results: list[dict] = []
        for name, module in self._model.named_modules():
            if isinstance(module, _get_wrapper_types()):
                inp = wrapper_inputs.get(name, model_inputs)
                results.append({
                    "name": name,
                    "type": type(module).__name__,
                    "latency_ms": _bench_single_module(module, inp, warmup, rep),
                })

        results.sort(key=lambda r: r["latency_ms"], reverse=True)
        return results

    # ------------------------------------------------------------------
    # Operator diagnostics
    # ------------------------------------------------------------------

    @torch.no_grad()
    def operator_summary(self, x: torch.Tensor | None = None) -> list[dict]:
        """Return wrapper-level kernel decisions and fallback reasons.

        If *x* is provided, a dry forward pass is run first so shape-specific
        decisions are populated.  Without *x*, the summary contains static
        wrapper metadata and any decisions already recorded by previous runs.
        """
        self.eval()
        if x is not None:
            _ = self._model(x)

        rows: list[dict] = [dict(row) for row in self._disabled_operators]
        for name, module in self._model.named_modules():
            if isinstance(module, _get_wrapper_types()):
                if hasattr(module, "describe"):
                    row = module.describe()
                else:
                    row = {"type": type(module).__name__}
                row["name"] = name
                rows.append(row)
        return rows

    @torch.no_grad()
    def benchmark_report(
        self,
        x: torch.Tensor,
        reference_model: nn.Module | None = None,
        warmup: int = 50,
        rep: int = 200,
        layer_warmup: int = 25,
        layer_rep: int = 100,
    ) -> dict:
        """Build an end-to-end benchmark report for JSON/CSV export."""
        self.eval()
        operators = self.operator_summary(x)
        clear_activation_int8_cache(reset_stats=True)
        tile_stats = self.benchmark(x, warmup=warmup, rep=rep)
        activation_cache_stats = get_activation_int8_cache_stats()
        layer_stats = self.benchmark_layers(
            x,
            warmup=layer_warmup,
            rep=layer_rep,
        )

        report: dict[str, Any] = {
            "device": str(x.device),
            "input_shape": list(x.shape),
            "input_dtype": str(x.dtype),
            "tilelang": tile_stats,
            "operators": operators,
            "layers": layer_stats,
            "summary": _summarize_operator_paths(operators),
            "activation_int8_cache": activation_cache_stats,
        }

        if reference_model is not None:
            reference_model.eval()
            ref_stats = _bench_model(reference_model, x, warmup, rep)
            report["pytorch"] = ref_stats
            report["speedup"] = (
                ref_stats["latency_ms"] / tile_stats["latency_ms"]
                if tile_stats["latency_ms"] > 0
                else float("nan")
            )

        return report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _summarize_timings(timings: list[float]) -> dict:
    """Compute summary statistics for a list of latency values (ms)."""
    t = torch.tensor(timings)
    return {
        "latency_ms": float(t.mean()),
        "std_ms": float(t.std(unbiased=False)),
        "min_ms": float(t.min()),
        "max_ms": float(t.max()),
    }


def _as_input_tuple(inputs) -> tuple:
    if isinstance(inputs, tuple):
        return inputs
    if isinstance(inputs, list):
        return tuple(inputs)
    return (inputs,)


def _summarize_operator_paths(operators: list[dict]) -> dict:
    summary = {
        "total_wrappers": len(operators),
        "tilelang_wrappers": 0,
        "fallback_wrappers": 0,
        "paths": {},
    }
    for row in operators:
        decision = row.get("decision") or {}
        path = decision.get("selected_path", "unknown")
        summary["paths"][path] = summary["paths"].get(path, 0) + 1
        if decision.get("uses_tilelang"):
            summary["tilelang_wrappers"] += 1
        else:
            summary["fallback_wrappers"] += 1
    return summary


@torch.no_grad()
def _bench_model(
    model: nn.Module,
    x: torch.Tensor,
    warmup: int,
    rep: int,
) -> dict:
    for _ in range(warmup):
        _ = model(x)

    if x.device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        timings = []
        for _ in range(rep):
            start.record()
            _ = model(x)
            end.record()
            torch.cuda.synchronize()
            timings.append(start.elapsed_time(end))
    else:
        timings = []
        for _ in range(rep):
            t0 = time.perf_counter()
            _ = model(x)
            timings.append((time.perf_counter() - t0) * 1000.0)
    return _summarize_timings(timings)


def _bench_single_module(
    module: nn.Module,
    inputs,
    warmup: int,
    rep: int,
) -> float:
    """Profile a single module's forward pass."""
    if not isinstance(inputs, tuple):
        inputs = (inputs,)
    x = inputs[0]
    for _ in range(warmup):
        _ = module(*inputs)

    if x.device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        timings = []
        for _ in range(rep):
            start.record()
            _ = module(*inputs)
            end.record()
            torch.cuda.synchronize()
            timings.append(start.elapsed_time(end))
    else:
        timings = []
        for _ in range(rep):
            t0 = time.perf_counter()
            _ = module(*inputs)
            timings.append((time.perf_counter() - t0) * 1000.0)

    return float(torch.tensor(timings).mean())


def _get_wrapper_types() -> tuple[type, ...]:
    """Import-internal helper to avoid circular imports."""
    from .MiCoTileGen import _BitLinearWrapper, _BitConv2dWrapper, _FlashAttentionWrapper
    return (_BitLinearWrapper, _BitConv2dWrapper, _FlashAttentionWrapper)
