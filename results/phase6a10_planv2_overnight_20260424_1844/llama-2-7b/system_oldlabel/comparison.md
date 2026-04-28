# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照

> 生成时间：2026-04-24 19:18
> 模型：Qwen2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090
> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照
> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak

## ctx = 512

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 40.99 ± 0.79 (p50 41.18) | 24.40 | 4090.6 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 30.33 ± 1.18 (p50 30.88) | 33.01 | 3888.1 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 30.16 ± 1.09 (p50 30.49) | 33.20 | 3888.1 | 128.0 |
| AWQ + Fused INT2 v2 | 35.54 ± 1.62 (p50 36.17) | 28.19 | 3981.8 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 35.42 ± 1.46 (p50 36.11) | 28.28 | 3989.8 | 128.0 |

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 39.85 ± 0.72 (p50 39.97) | 25.10 | 5026.4 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 26.39 ± 1.00 (p50 26.74) | 37.94 | 4214.9 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 26.21 ± 0.52 (p50 26.46) | 38.17 | 4214.9 | 128.0 |
| AWQ + Fused INT2 v2 | 34.46 ± 0.76 (p50 34.83) | 29.03 | 4674.4 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 34.17 ± 1.71 (p50 34.83) | 29.33 | 4706.4 | 128.0 |

## ctx = 4096

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 36.68 ± 1.59 (p50 37.45) | 27.31 | 6201.4 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 20.92 ± 0.70 (p50 21.20) | 47.85 | 4664.4 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 20.74 ± 0.41 (p50 20.91) | 48.22 | 4664.4 | 128.0 |
| AWQ + Fused INT2 v2 | 32.74 ± 0.54 (p50 32.99) | 30.55 | 5497.4 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 32.19 ± 1.14 (p50 32.77) | 31.10 | 5561.4 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 31.48 ± 1.22 (p50 31.99) | 31.80 | 8637.6 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 10.50 ± 0.03 (p50 10.50) | 95.27 | 5563.6 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 10.48 ± 0.04 (p50 10.48) | 95.46 | 5563.6 | 128.0 |
| AWQ + Fused INT2 v2 | 18.73 ± 0.01 (p50 18.74) | 53.38 | 7229.6 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 18.57 ± 0.01 (p50 18.58) | 53.85 | 7357.6 | 128.0 |

---

## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
| --- | --- | --- | --- |
| ctx=512 | +17.8% | +17.5% | -0.3% |
| ctx=2048 | +31.5% | +30.4% | -0.8% |
| ctx=4096 | +57.8% | +55.2% | -1.7% |
| ctx=8192 | +78.8% | +77.3% | -0.9% |

## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）

| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |
| --- | --- | --- |
| ctx=512 | +17.2% | +16.8% |
| ctx=2048 | +30.6% | +29.5% |
| ctx=4096 | +56.5% | +53.9% |
| ctx=8192 | +78.5% | +76.9% |

