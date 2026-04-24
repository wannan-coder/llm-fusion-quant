# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照

> 生成时间：2026-04-24 18:13
> 模型：Qwen2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090
> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照
> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak

## ctx = 512

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 44.34 ± 0.19 (p50 44.28) | 22.55 | 5471.8 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 33.02 ± 0.59 (p50 33.18) | 30.29 | 5438.5 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 32.89 ± 0.34 (p50 32.92) | 30.41 | 5438.5 | 128.0 |
| AWQ + Fused INT2 v2 | 38.66 ± 0.56 (p50 38.85) | 25.87 | 5452.5 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 37.74 ± 1.73 (p50 38.45) | 26.54 | 5453.4 | 128.0 |

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 42.12 ± 2.13 (p50 42.94) | 23.80 | 5819.9 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 31.66 ± 0.61 (p50 31.96) | 31.60 | 5717.0 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 31.54 ± 0.24 (p50 31.57) | 31.71 | 5717.0 | 128.0 |
| AWQ + Fused INT2 v2 | 37.09 ± 1.54 (p50 37.66) | 27.00 | 5773.0 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 36.88 ± 1.21 (p50 37.30) | 27.14 | 5776.5 | 128.0 |

## ctx = 4096

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 40.08 ± 0.52 (p50 40.21) | 24.95 | 6155.5 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 29.39 ± 0.66 (p50 29.59) | 34.04 | 5957.5 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 29.09 ± 1.09 (p50 29.59) | 34.41 | 5957.5 | 128.0 |
| AWQ + Fused INT2 v2 | 34.76 ± 1.47 (p50 35.32) | 28.81 | 6070.0 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 34.31 ± 1.91 (p50 35.18) | 29.22 | 6077.0 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 34.89 ± 0.11 (p50 34.87) | 28.66 | 6937.7 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 26.29 ± 0.25 (p50 26.23) | 38.04 | 6550.7 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 26.61 ± 0.33 (p50 26.53) | 37.58 | 6550.7 | 128.0 |
| AWQ + Fused INT2 v2 | 31.14 ± 0.55 (p50 31.39) | 32.12 | 6774.7 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 30.89 ± 0.95 (p50 31.26) | 32.40 | 6788.7 | 128.0 |

---

## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
| --- | --- | --- | --- |
| ctx=512 | +17.6% | +14.8% | -2.4% |
| ctx=2048 | +17.6% | +16.9% | -0.6% |
| ctx=4096 | +19.5% | +17.9% | -1.3% |
| ctx=8192 | +17.0% | +16.1% | -0.8% |

## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）

| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |
| --- | --- | --- |
| ctx=512 | +17.1% | +14.3% |
| ctx=2048 | +17.2% | +16.5% |
| ctx=4096 | +18.3% | +16.7% |
| ctx=8192 | +18.5% | +17.5% |

