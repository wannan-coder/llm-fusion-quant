# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照

> 生成时间：2026-04-27 11:20
> 模型：Llama-3-8B (AWQ W4A16) | 硬件：单卡 RTX 4090
> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照
> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak

## ctx = 512

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 40.45 ± 0.40 (p50 40.49) | 24.72 | 5592.9 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 29.42 ± 0.59 (p50 29.68) | 34.00 | 5538.9 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 29.04 ± 1.13 (p50 29.09) | 34.48 | 5538.9 | 128.0 |
| AWQ + Fused INT2 v2 | 35.47 ± 0.37 (p50 35.48) | 28.20 | 5570.9 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 34.70 ± 1.68 (p50 35.22) | 28.88 | 5572.9 | 128.0 |

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 39.41 ± 0.45 (p50 39.51) | 25.38 | 6015.7 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 27.50 ± 0.68 (p50 27.64) | 36.39 | 5799.7 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 27.39 ± 0.85 (p50 27.63) | 36.54 | 5799.7 | 128.0 |
| AWQ + Fused INT2 v2 | 33.02 ± 1.61 (p50 33.53) | 30.35 | 5927.7 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 32.95 ± 1.47 (p50 33.08) | 30.40 | 5935.7 | 128.0 |

## ctx = 4096

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 35.93 ± 1.82 (p50 36.58) | 27.90 | 6448.8 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 25.38 ± 0.52 (p50 25.40) | 39.42 | 6016.8 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 25.13 ± 0.90 (p50 25.48) | 39.84 | 6016.8 | 128.0 |
| AWQ + Fused INT2 v2 | 31.11 ± 1.70 (p50 31.72) | 32.23 | 6272.8 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 31.36 ± 1.36 (p50 31.87) | 31.94 | 6288.8 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 30.58 ± 1.16 (p50 31.02) | 32.74 | 7427.0 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 22.03 ± 0.69 (p50 22.06) | 45.43 | 6563.0 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 21.26 ± 0.98 (p50 21.22) | 47.13 | 6563.0 | 128.0 |
| AWQ + Fused INT2 v2 | 27.25 ± 1.01 (p50 27.44) | 36.74 | 7075.0 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 26.76 ± 1.81 (p50 27.86) | 37.51 | 7107.0 | 128.0 |

---

## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
| --- | --- | --- | --- |
| ctx=512 | +22.2% | +19.5% | -2.2% |
| ctx=2048 | +20.5% | +20.3% | -0.2% |
| ctx=4096 | +23.8% | +24.8% | +0.8% |
| ctx=8192 | +28.2% | +25.9% | -1.8% |

## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）

| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |
| --- | --- | --- |
| ctx=512 | +20.6% | +17.9% |
| ctx=2048 | +20.1% | +19.8% |
| ctx=4096 | +22.6% | +23.6% |
| ctx=8192 | +23.7% | +21.5% |

