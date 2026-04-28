# Phase 6A.10d Kernel Time Breakdown (qwen2-7b)

> 生成时间：2026-04-24 18:56
> 协议：每 config × ctx 跑 3 次 generate gen_len=64，
> Fused 路径用 monkey-patch 累计 quantize/dequantize CUDA wall time

## ctx = 2048

| 配置 | tps mean | ms/tok mean | quantize ms | dequantize ms | attention+其他 ms | %量化 | %反量化 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hqq_axis1 | 30.30 | 33.02 | (unmeasured) | (unmeasured) | (unmeasured) | — | — |
| fused_int2_v2 | 34.35 | 29.11 | 7.5 | 155.3 | 1700.4 | 0.4% | 8.3% |
| fused_adaptive_v2 | 31.60 | 31.78 | 8.4 | 173.2 | 1852.1 | 0.4% | 8.5% |

**说明**：
- HQQ baseline 不能用 monkey-patch（HQQ 内部走 transformers QuantizedCache 的 _quantize/_dequantize），所以 quantize/dequantize 列为空
- Fused 路径的 quantize 主要发生在 prefill + 残差满后重新量化；dequantize 每个 decode step 都走
- attention+其他 = total - quantize - dequantize（包括 model.forward 的全部其他开销）

## ctx = 8192

| 配置 | tps mean | ms/tok mean | quantize ms | dequantize ms | attention+其他 ms | %量化 | %反量化 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hqq_axis1 | 26.85 | 37.24 | (unmeasured) | (unmeasured) | (unmeasured) | — | — |
| fused_int2_v2 | 29.59 | 33.80 | 8.4 | 179.4 | 1975.5 | 0.4% | 8.3% |
| fused_adaptive_v2 | 28.55 | 35.15 | 8.6 | 188.5 | 2052.2 | 0.4% | 8.4% |

**说明**：
- HQQ baseline 不能用 monkey-patch（HQQ 内部走 transformers QuantizedCache 的 _quantize/_dequantize），所以 quantize/dequantize 列为空
- Fused 路径的 quantize 主要发生在 prefill + 残差满后重新量化；dequantize 每个 decode step 都走
- attention+其他 = total - quantize - dequantize（包括 model.forward 的全部其他开销）

