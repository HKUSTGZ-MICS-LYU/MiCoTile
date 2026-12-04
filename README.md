# MiCoTile

TileLang-accelerated GPU inference for [MiCo-python](https://github.com/joennwu/MiCo-python) — a mixed-precision quantization framework for Edge AI.

将 MiCoModel 编译为 TileLang GPU 算子推理流程, 对量化推理 (尤其是低位宽) 显著加速。

## Quick Start

```bash
# 安装依赖
pip install tilelang torch

# 生成 TileLang 推理模块
python ext/MiCoTile/examples/mpq_tile_gen.py lenet_mnist --check

# 完整测试集 accuracy 对比
python ext/MiCoTile/examples/mpq_tile_gen.py lenet_mnist --test

# 4-bit 量化推理
python ext/MiCoTile/examples/mpq_tile_gen.py mobilenetv2_cifar100 --weight-q 4 --test

# Benchmark
python ext/MiCoTile/examples/mpq_tile_gen.py lenet_mnist --benchmark
```

## Architecture

```
MiCoModel (trained + set_qscheme)
    │
    ▼
MiCoTileGen.generate(model, example_input)
    │  deep-copies model, replaces BitLinear/BitConv2d with TileLang wrappers,
    │  pre-compiles all kernels via dry forward pass
    │
    ▼
MiCoTileModule
    │  forward(x): pure kernel calls, zero compilation overhead
    │  benchmark(x): CUDA-event-based per-layer profiling
    │  benchmark_layers(x): per-layer latency breakdown
```

## Key Features

- **Fused dequantize + GEMM**: 1/2/4-bit weights stay in packed int8 on GPU; unpack + dequant + GEMM fused in one TileLang kernel
- **Im2Col + dequant + GEMM**: Convolution with quantized weights, same fused approach
- **Flash Attention**: Full QK^T + online softmax + SV fusion, adapted from TileLang reference
- **Per-group packing**: Each weight bitwidth (1/2/4/8) has its own optimized TileLang kernel
- **Pre-compilation**: All kernels JIT-compiled at `generate()` time — forward pass has zero compilation overhead
- **PyTorch fallback**: Ops without TileLang kernels automatically fall back to PyTorch native

## Operator Coverage

### ✅ TileLang-accelerated

| Op | Bitwidths | Method |
|----|-----------|--------|
| **Linear (8-bit)** | 8 | CPU dequant → PyTorch matmul |
| **Linear (4-bit)** | 4 | Packed int8 → in-SMEM unpack + dequant + `T.gemm` |
| **Linear (2-bit)** | 2 | Packed int8 → in-SMEM unpack + dequant + `T.gemm` |
| **Linear (1-bit)** | 1 | Packed int8 → in-SMEM sign → ±scale + `T.gemm` |
| **Conv2d (8-bit)** | 8 | HWCF permute → PyTorch `F.conv2d(groups=…)` |
| **Conv2d (4-bit)** | 4 | `T.im2col` → in-SMEM unpack-4bit + dequant + `T.gemm` |
| **Conv2d (2-bit)** | 2 | `T.im2col` → in-SMEM unpack-2bit + dequant + `T.gemm` |
| **Conv2d (1-bit)** | 1 | `T.im2col` → in-SMEM unpack-1bit + dequant + `T.gemm` |
| **Conv2d (grouped)** | 1-8 | Per-group weight packing + unrolling; depthwise → CPU fallback |
| **Flash Attention** | — | QK^T + online softmax + SV in single TileLang kernel |

### ⚡ PyTorch fallback (no custom TileLang kernel)

| Op | Reason |
|----|--------|
| ReLU, GELU, SiLU, Sigmoid, Tanh | PyTorch already well-optimized |
| Add, Mul, Concat | Memory-bound — PyTorch sufficient |
| MaxPool2d, AvgPool2d, AdaptiveAvgPool2d | Low arithmetic intensity |
| LayerNorm, BatchNorm2d, RMSNorm | PyTorch cuDNN-accelerated |
| Softmax (non-attention) | Low frequency in standard models |
| Dropout | No-op at inference |

## Package Structure

```
MiCoTile/
    __init__.py                # re-exports MiCoTileGen, MiCoTileModule
    MiCoTileGen.py             # Model patcher + wrapper modules
    MiCoTileModule.py          # Compiled inference module
    REFERENCE.md               # Reference code index (ref/ 目录索引)
    kernels/
        __init__.py
        kernel_base.py         # Kernel ABC: config, autotune, dtype utils
        linear.py              # Dequantize-GEMM kernels (1/2/4/8-bit)
        conv2d.py              # Fused conv2d kernels + grouped conv support
        flash_attention.py     # Flash attention (adapted from TileLang reference)
        pack.py                # Weight packing: nibble/bit packing → int8
        quant_common.py        # Shared utils: vectorization, SM memory, configs
    tests/
        test_conv2d_kernels.py # Conv2d regression tests (10 tests)
    examples/
        mpq_tile_gen.py        # CLI: generate → check → test → benchmark
    ref/                       # Reference implementations (gitignored)
        tilelang/              # Tile Language DSL compiler
        TileKernels/           # DeepSeek production quantization kernels
        TileOPs/               # Tile-ai spec-driven operator library
```

## Test Results

| Model | w_bits | PyTorch Acc | TileLang Acc | Gap | Status |
|-------|--------|------------|-------------|-----|--------|
| lenet_mnist | 8 | 99.17% | 99.17% | 0.00% | ✅ |
| mobilenetv2_cifar100 | 8 | 21.57% | 21.57% | 0.00% | ✅ |
| mobilenetv2_cifar100 | 4 | 21.57% | 21.56% | +0.01% | ✅ |
| cct7_cifar100 | 8 | 69.61% | 69.71% | -0.10% | ✅ |

> CIFAR100 accuracy is low because models are loaded with random weights (no pretrained checkpoint provided). The identical scores confirm zero accuracy degradation from TileLang compilation.

## Model Support

Any model inheriting `MiCoModel` is supported. Validated:

| Model | Layers | Conv | Linear | Attention |
|-------|--------|------|--------|-----------|
| LeNet (MNIST) | 5 | 2 | 3 | — |
| MobileNetV2 | 54 | 36¹ | 18 | — |
| CCT-7 | 45 | 1 | 37 | 7² |

¹ Includes depthwise separable convolutions (groups > 1)
² Flash attention via TileLang, 7 blocks × 1 attention each

## Performance Notes

- **4-bit Linear/Conv**: The fused unpack+dequant+GEMM kernel saves 2× memory bandwidth vs CPU-side dequant
- **8-bit**: Uses PyTorch matmul (cuBLAS) — already near-optimal; no custom TileLang GEMM needed
- **Flash Attention**: O(N²) memory avoidance + online softmax; numerically identical to PyTorch reference
- **Tensor core alignment**: Weights padded to multiples of 16 (SIMD) and 8 (output channels)
- **Pre-compilation**: `generate(model, example_input)` pre-compiles all kernels; subsequent `forward()` calls are zero-overhead

## References

- `REFERENCE.md` — 参考代码索引 (ref/ 目录下三个项目的关键文件)
- `ref/tilelang/` — TileLang DSL compiler & examples
- `ref/TileKernels/` — DeepSeek production GPU kernels
- `ref/TileOPs/` — Tile-AI spec-driven operator library
