# MiCoTile Reference Index

> 快速查阅 `MiCoTile/ref/` 下三个参考项目中的关键代码位置。
> 生成日期: 2026-07-07

---

## 1. 项目概览

| 项目 | 来源 | 用途 | 我们参考了什么 |
|------|------|------|---------------|
| **tilelang** | `tile-ai/tilelang` | GPU kernel DSL 编译器 | 内核写法、TIR API、量化工具 |
| **TileKernels** | `deepseek-ai/TileKernels` | 生产级 LLM 量化内核 | per-channel/per-token 量化、打包格式、性能模式 |
| **TileOPs** | `tile-ai/TileOPs` | 算子库(Op/Kernel分两层) | 架构模式、Kernel基类、autotune、roofline 评估 |

---

## 2. GEMM / 矩阵乘法

### 2.1 纯 GEMM (无量化)

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/tilelang/examples/gemm/` | 多种 GEMM 实现(matmul, 自动调优, 自动调优+注释) | ★★★ |
| `ref/tilelang/examples/gemv/example_gemv.py` | GEMV 多种策略: naive, split-k, vectorized, TVM thread-reduce | ★★ |
| `ref/TileOPs/tileops/kernels/gemm.py` | 生产级 GEMM: TMA + WGMMA + warp-specialized (Hopper) | ★★★ |

**关键 API 模式:**
```python
@tilelang.jit(out_idx=[2])
def gemm(block_M=64, ...):
    M, N, K = T.int32(), T.int32(), T.int32()
    @T.prim_func
    def main(A: T.Tensor((M,K), "float16"), B: T.Tensor((K,N), "float16"), C: T.Tensor((M,N), "float16")):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by):
            As = T.alloc_shared((block_M, block_K), "float16")
            Bs = T.alloc_shared((block_K, block_N), "float16")
            Cl = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(Cl)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by*block_M:, ko*block_K:], As)
                T.copy(B[ko*block_K:, bx*block_N:], Bs)
                T.gemm(As, Bs, Cl)
            for i,j in T.Parallel(block_M, block_N):
                if ... < M and ... < N:
                    C[...] = T.cast(Cl[i,j], "float16")
    return main
```

### 2.2 Dequantize GEMM (我们的核心模式)

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/tilelang/examples/dequantize_gemm/example_dequant_gemv_fp16xint4.py` | **4-bit 反量化 GEMV**: LOP3 快速解码, 打包 int8→int4 解包 | ★★★ |
| `ref/tilelang/examples/dequantize_gemm/example_dequant_gemm_fine_grained.py` | 细粒度反量化 GEMM (per-thread dequant) | ★★★ |
| `ref/tilelang/examples/dequantize_gemm/example_dequant_gemm_fp4_hopper.py` | FP4 反量化 (Hopper) | ★★ |
| `ref/tilelang/examples/dequantize_gemm/example_dequant_gemm_bf16_fp4_hopper.py` | BF16×FP4 反量化 | ★ |
| `ref/tilelang/examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_hopper.py` | BF16×MXFP4 | ★ |
| `ref/tilelang/examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_cdna4.py` | AMD CDNA4 上的 BF16×MXFP4 | ★ |
| `ref/tilelang/examples/bitnet-1.58b/` | **BitNet 1.58-bit** 量化推理 + vLLM 集成 | ★★★ |

**关键打包/解包 API:**
```python
from tilelang.quantize import (
    _tir_packed_int_to_int_convert,   # TIR 内联解包函数
    interleave_weight,                  # LOP3 优化权重排布
    get_lop3_intrin_group,             # LOP3 快速解码 intrinsic
)
```

---

## 3. 卷积

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/tilelang/examples/convolution/example_convolution.py` | **im2col + GEMM 实现卷积**: NHWC 输入, T.im2col API | ★★★ |
| `ref/tilelang/examples/convolution/example_convolution_autotune.py` | 卷积自动调优版 | ★★ |
| `ref/TileOPs/tileops/kernels/convolution.py` | 生产级卷积内核 | ★★ |

**关键 T.im2col API:**
```python
T.im2col(img, col, nhw_step, c_step, kernel, stride, dilation, pad)
# img:  输入 (NHWC)
# col:  输出共享内存缓冲区
# nhw_step: N*H*W 维度分块索引
# c_step:   C 维度分块索引
# kernel: 正方形核大小 (单 int)
```

---

## 4. 量化

### 4.1 TileKernels 量化内核 (生产级参考)

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/TileKernels/tile_kernels/quant/types.py` | QuantTensor 类型定义 | ★ |
| `ref/TileKernels/tile_kernels/quant/common.py` | 共享常量/工具 | ★ |
| `ref/TileKernels/tile_kernels/quant/per_channel_cast_kernel.py` | per-channel 量化 | ★★★ |
| `ref/TileKernels/tile_kernels/quant/per_token_cast_kernel.py` | per-token 量化 (LLM 推理常用) | ★★★ |
| `ref/TileKernels/tile_kernels/quant/per_block_cast_kernel.py` | per-block 量化 | ★★ |
| `ref/TileKernels/tile_kernels/quant/per_channel_cast_fused_kernel.py` | 融合 per-channel cast | ★★ |
| `ref/TileKernels/tile_kernels/quant/cast_back_kernel.py` | 反量化 (cast back) | ★★ |

### 4.2 TileLang 量化工具

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/tilelang/tilelang/quantize/` | 打包/解包工具: LOP3, interleave_weight | ★★★ |

### 4.3 TileOPs FP8 量化

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/TileOPs/tileops/kernels/fp8_quant.py` | FP8 量化内核 | ★ |
| `ref/TileOPs/tileops/manifest/` 中的量化相关 YAML | 量化算子 manifest 规格 | ★ |

---

## 5. Elementwise / 逐元素算子

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/tilelang/examples/elementwise/` | elementwise 例子 | ★ |
| `ref/TileOPs/tileops/kernels/elementwise.py` | **66 个**生产级 elementwise 内核: Unary/Binary/FusedGated 模板, 模式调度, FP8 处理 | ★★★ |
| `ref/TileOPs/tileops/manifest/elementwise_binary.yaml` | 二元算子 manifest 规格 | ★ |
| `ref/TileOPs/tileops/manifest/elementwise_unary_math.yaml` | 一元数学算子规格 | ★ |
| `ref/TileOPs/tileops/manifest/elementwise_unary_activation.yaml` | 激活函数规格 | ★ |

**三种 strategy 模式 (来自 TileOPs):**
- `direct`: 1 element per thread, 最简单
- `explicit_parallel`: N elements per thread via T.Parallel
- `register_copy`: fragment load → compute → fragment store (unary only)

---

## 6. 其他算子

### 6.1 归一化 / Normalization
| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/tilelang/examples/norm/` | RMSNorm, LayerNorm | ★★ |
| `ref/TileOPs/tileops/kernels/norm/` | BatchNorm, GroupNorm, InstanceNorm, RMSNorm | ★★ |
| `ref/TileOPs/tileops/manifest/normalization.yaml` | 归一化算子 manifest | ★ |

### 6.2 池化 / Pooling
| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/TileOPs/tileops/kernels/pool/` | 池化内核 | ★ |
| `ref/TileOPs/tileops/manifest/pool.yaml` | 池化 manifest | ★ |

### 6.3 Softmax / Attention
| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/tilelang/examples/online_softmax/` | Online Softmax | ★ |
| `ref/TileOPs/tileops/kernels/online_softmax.py` | 生产级 online softmax | ★★ |
| `ref/tilelang/examples/flash_attention/` | FlashAttention | ★ |
| `ref/tilelang/examples/deepseek_mla/` | MLA (Multi-head Latent Attention) | ★★ |
| `ref/TileOPs/tileops/manifest/attention.yaml` | Attention manifest | ★ |

---

## 7. 内核基础设施

### 7.1 内核基类 + 自动调优

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/TileOPs/tileops/kernels/kernel_base.py` | **Kernel ABC**: dtype 转换, config/autotune, arch 检测 | ★★★ |
| `ref/TileOPs/tileops/ops/op_base.py` | **Op ABC**: manifest 驱动的算子基类, roofline 评估 | ★★ |

**自动调优模式:**
```python
class MyKernel(Kernel):
    autotune_configs = [
        {"block_M": 64, "block_N": 64, ...},
        ...
    ]
    def autotune(self, warmup=25, rep=50):
        @tilelang.autotune(configs=self.autotune_configs, warmup=warmup, rep=rep)
        tuned = autotune(...)(self.kernel)
        self.config = tuned(...).config
```

### 7.2 算子层 + Manifest

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/TileOPs/tileops/manifest/*.yaml` | 算子规格: 签名, 数据类型, roofline, workloads | ★★ |
| `ref/TileOPs/docs/design/architecture.md` | TileOPs 系统架构 (M1-M8 模块) | ★ |
| `ref/TileOPs/docs/design/ops-design.md` | 如何添加新算子 (步骤 1-7) | ★★ |
| `ref/TileOPs/docs/design/ops-design-reference.md` | 算子接口详细参考 | ★ |
| `ref/TileOPs/docs/design/roofline.md` | roofline 性能模型规格 | ★ |
| `ref/TileOPs/docs/design/testing.md` | 测试框架 | ★★ |

---

## 8. 低比特特化

| 文件 | 说明 | 优先级 |
|------|------|--------|
| `ref/tilelang/examples/gemm_int4/` | INT4 GEMM | ★★ |
| `ref/tilelang/examples/gemm_fp8/` | FP8 GEMM | ★ |
| `ref/tilelang/examples/bitnet-1.58b/` | **BitNet b1.58**: 2-bit 权重量化, vLLM 集成 | ★★★ |
| `ref/tilelang/examples/deepseek_deepgemm/` | DeepSeek FP8 GEMM | ★ |

---

## 9. 与 MiCoTile 的映射关系

| MiCoTile 文件 | 参考来源 |
|---------------|----------|
| `MiCoTile/kernels/kernel_base.py` | `ref/TileOPs/tileops/kernels/kernel_base.py` |
| `MiCoTile/kernels/linear.py` | `ref/tilelang/examples/dequantize_gemm/` + `ref/TileOPs/tileops/kernels/gemm.py` |
| `MiCoTile/kernels/conv2d.py` | `ref/tilelang/examples/convolution/` + `ref/tilelang/examples/dequantize_gemm/` |
| `MiCoTile/kernels/pack.py` | `ref/tilelang/tilelang/quantize/` + `ref/TileKernels/tile_kernels/quant/` |

---

## 10. 未来扩展方向参考

| 能力 | 参考来源 |
|------|----------|
| RMSNorm / LayerNorm 融合 | `ref/tilelang/examples/norm/` |
| FlashAttention (LLM需要) | `ref/tilelang/examples/flash_attention/` |
| FP8 量化推理 | `ref/tilelang/examples/gemm_fp8/` + `ref/TileOPs/tileops/kernels/fp8_quant.py` |
| 自动调优 | `ref/TileOPs/tileops/kernels/kernel_base.py` autotune 模式 |
| Hopper (SM90) 优化: TMA + WGMMA | `ref/TileOPs/tileops/kernels/gemm.py` |
| Manifest 驱动开发 | `ref/TileOPs/tileops/manifest/` + `ref/TileOPs/docs/design/ops-design.md` |
