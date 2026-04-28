# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照

> 生成时间：2026-04-24 19:53
> 模型：Qwen2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090
> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照
> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak

## ctx = 512

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 40.44 ± 0.99 (p50 40.87) | 24.74 | 5592.9 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 29.93 ± 0.45 (p50 30.05) | 33.41 | 5538.9 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 29.56 ± 1.27 (p50 30.01) | 33.88 | 5538.9 | 128.0 |
| AWQ + Fused INT2 v2 | 34.80 ± 1.77 (p50 35.58) | 28.80 | 5570.9 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 34.95 ± 1.71 (p50 35.56) | 28.67 | 5572.9 | 128.0 |

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 39.29 ± 0.46 (p50 39.39) | 25.45 | 6015.7 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 27.74 ± 0.85 (p50 28.05) | 36.07 | 5799.7 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 27.71 ± 1.22 (p50 28.17) | 36.15 | 5799.7 | 128.0 |
| AWQ + Fused INT2 v2 | 33.85 ± 1.43 (p50 34.41) | 29.59 | 5927.7 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 33.66 ± 1.63 (p50 34.47) | 29.77 | 5935.7 | 128.0 |

## ctx = 4096

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 36.02 ± 1.50 (p50 36.62) | 27.80 | 6448.8 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 25.51 ± 0.66 (p50 25.94) | 39.22 | 6016.8 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 25.66 ± 0.67 (p50 25.77) | 39.00 | 6016.8 | 128.0 |
| AWQ + Fused INT2 v2 | 31.80 ± 1.34 (p50 32.45) | 31.50 | 6272.8 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 31.85 ± 0.63 (p50 32.13) | 31.41 | 6288.8 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 30.56 ± 1.35 (p50 31.18) | 32.78 | 7427.0 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 22.41 ± 0.49 (p50 22.50) | 44.64 | 6563.0 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 21.83 ± 0.55 (p50 22.12) | 45.83 | 6563.0 | 128.0 |
| AWQ + Fused INT2 v2 | 27.44 ± 1.09 (p50 27.85) | 36.49 | 7075.0 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 27.35 ± 0.51 (p50 27.32) | 36.57 | 7107.0 | 128.0 |

---

## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
| --- | --- | --- | --- |
| ctx=512 | +17.7% | +18.2% | +0.4% |
| ctx=2048 | +22.2% | +21.5% | -0.6% |
| ctx=4096 | +23.9% | +24.1% | +0.2% |
| ctx=8192 | +25.7% | +25.3% | -0.3% |

## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）

| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |
| --- | --- | --- |
| ctx=512 | +16.3% | +16.7% |
| ctx=2048 | +22.0% | +21.3% |
| ctx=4096 | +24.6% | +24.8% |
| ctx=8192 | +22.5% | +22.1% |

