# Phase 6A.15 KIVI 官方实现与 v2 Triton 数值等价性对比

> 生成时间：2026-04-28 11:29
> 协议：合成 K/V 张量 [1, 8, 2048, 128] fp16，应用两种实现的量化+反量化，比较 MSE
> KIVI 实现：从 `KIVI/models/utils_quant.py` 抽 `process_input` / `process_input_by_channel` + simulate 模式（绕开 CUDA pack/unpack，仅做量化数学）
> v2 实现：`quantization/kivi/fused_attention_v2.py` 的 `quantize_k_per_channel` / `quantize_v_per_token`

## 等价性判定标准

**MSE(KIVI vs ours) < 1e-4** 即视为数值等价（fp16 精度下的浮点误差范围）。

## 主结果表

| 分布 | 配置 | K MSE(KIVI↔ours) | V MSE(KIVI↔ours) | 等价？ |
| --- | --- | --- | --- | --- |
| standard_normal | g=32, bits=2 | 3.59e-04 | 6.15e-04 | ⚠ |
| standard_normal | g=64, bits=2 | 3.17e-04 | 8.37e-04 | ⚠ |
| standard_normal | g=64, bits=4 | 1.54e-04 | 1.85e-04 | ⚠ |
| with_outlier | g=32, bits=2 | 2.59e-02 | 6.26e-04 | ⚠ |
| with_outlier | g=64, bits=2 | 1.82e-02 | 8.31e-04 | ⚠ |
| with_outlier | g=64, bits=4 | 8.85e-03 | 1.81e-04 | ⚠ |
| biased | g=32, bits=2 | 3.13e-04 | 6.45e-04 | ⚠ |
| biased | g=64, bits=2 | 3.13e-04 | 8.02e-04 | ⚠ |
| biased | g=64, bits=4 | 1.59e-04 | 1.85e-04 | ⚠ |

## 详细：两种实现各自的量化误差（vs 原始 K/V）

| 分布 | 配置 | K err KIVI (%) | K err ours (%) | V err KIVI (%) | V err ours (%) |
| --- | --- | --- | --- | --- | --- |
| standard_normal | g=32, bits=2 | 40.82 | 40.82 | 40.86 | 40.86 |
| standard_normal | g=64, bits=2 | 47.70 | 47.70 | 47.73 | 47.73 |
| standard_normal | g=64, bits=4 | 9.49 | 9.49 | 9.50 | 9.50 |
| with_outlier | g=32, bits=2 | 40.97 | 40.97 | 40.85 | 40.84 |
| with_outlier | g=64, bits=2 | 47.72 | 47.72 | 47.71 | 47.71 |
| with_outlier | g=64, bits=4 | 9.53 | 9.53 | 9.49 | 9.48 |
| biased | g=32, bits=2 | 36.35 | 36.35 | 39.05 | 39.05 |
| biased | g=64, bits=2 | 42.45 | 42.45 | 45.66 | 45.66 |
| biased | g=64, bits=4 | 8.46 | 8.46 | 9.08 | 9.08 |

**两种实现的 quantization error 应该数值上几乎相同**。如果差距 < 0.5%，
进一步说明两实现等价。

