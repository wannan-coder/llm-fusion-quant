# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照

> 生成时间：2026-04-27 18:32
> 模型：Llama-3-8B (AWQ W4A16) | 硬件：单卡 RTX 4090
> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照
> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 121.93 ± 2.21 (p50 122.26) | 32.81 | 7427.0 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 89.11 ± 1.39 (p50 89.19) | 44.90 | 6563.0 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 87.04 ± 3.35 (p50 87.69) | 46.01 | 6563.0 | 128.0 |
| AWQ + Fused INT2 v2 | 107.93 ± 3.78 (p50 109.59) | 37.10 | 7075.0 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 108.85 ± 1.43 (p50 109.49) | 36.75 | 7107.0 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 67.21 ± 0.22 (p50 67.15) | 59.52 | 13296.1 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 35.32 ± 0.31 (p50 35.13) | 113.25 | 9840.1 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 33.59 ± 0.43 (p50 33.38) | 119.08 | 9840.1 | 128.0 |
| AWQ + Fused INT2 v2 | 49.09 ± 0.04 (p50 49.11) | 81.49 | 11888.1 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 48.80 ± 0.05 (p50 48.81) | 81.96 | 12016.1 | 128.0 |

---

## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
| --- | --- | --- | --- |
| ctx=2048 | +24.0% | +25.1% | +0.9% |
| ctx=8192 | +46.1% | +45.3% | -0.6% |

## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）

| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |
| --- | --- | --- |
| ctx=2048 | +21.1% | +22.2% |
| ctx=8192 | +39.0% | +38.2% |

