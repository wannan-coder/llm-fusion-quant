# Phase 6A.10d 结果说明：Kernel Time Breakdown (qwen2-7b)

## 作用

PLAN_v2 Exp-D：解释 "Fused 比 HQQ +17% tps" 的来源。
通过 monkey-patch v2 的 quantize/dequantize 函数，累计 CUDA wall time，
得到每个 decode 阶段的时间占比。

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | 主表：tps / ms/tok / quantize / dequantize / attention+其他 时间分解 |
| `breakdown.json` | 全数值（per-run）|
| `RESULTS_README.md` | 本文件 |

## 局限

- HQQ baseline 没分解（它内部不走我们的 patch 点），只有 fused 配置有详细分解
- 这个测量是 wall time（含 CUDA sync 开销），不是纯 GPU kernel 时间，但对比有效
- attention 时间是 total - cache 时间，包含了 forward 的所有其他开销
