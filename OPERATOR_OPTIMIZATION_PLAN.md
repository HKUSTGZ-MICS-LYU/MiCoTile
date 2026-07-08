# MiCoTile Operator Optimization Plan

## Current v1 Implementation

This pass implements the first optimization layer from the plan: make end-to-end
performance explainable and prevent known slow paths from being forced into the
model.

- `MiCoTile.selector` records shape-aware kernel decisions and fallback reasons.
- `MiCoTileModule.benchmark_report()` emits model latency, PyTorch latency,
  speedup, per-layer latency, and per-operator decisions.
- `MiCoTile/examples/mpq_tile_gen.py` can write JSON/CSV reports with
  `--report-json` and `--report-csv`.
- `MiCoTile/benchmarks/benchmark_ops.py` runs the same report format over
  multiple model names.

## Conservative Dispatch Defaults

- 8-bit conv stays on PyTorch conv2d until a fused path is proven faster in
  end-to-end reports.
- Grouped/depthwise conv falls back to PyTorch because the current fused path
  would launch once per group.
- Small low-bit linear falls back to raw qweight dequant instead of packed
  fallback, preserving MiCo PTQ semantics for 1/2-bit weights.
- 1-bit weights with exact zeros keep raw qweight semantics instead of packed
  binary semantics.

## Next Kernel Work

- Linear: port the interleaved and LOP3-style int4/int2 unpack patterns from
  `ref/tilelang/examples/dequantize_gemm` and add small-M GEMV kernels.
- Conv2d: add grouped-conv-in-one-grid and shape autotune using the convolution
  autotune reference.
- Attention/fallback ops: optimize only after reports show norm, transpose,
  softmax, or QKV layout transforms dominate end-to-end latency.

## Acceptance Flow

Run correctness first:

```bash
pytest -q MiCoTile/tests
```

Then run CUDA benchmark smoke tests:

```bash
pytest -q MiCoTile/tests --run-micotile-benchmarks
```

Generate an end-to-end report:

```bash
python MiCoTile/examples/mpq_tile_gen.py lenet_mnist \
  --weight-q 4 --act-q 8 --benchmark \
  --report-json output/micotile/lenet_w4a8.json \
  --report-csv output/micotile/lenet_w4a8.csv
```
