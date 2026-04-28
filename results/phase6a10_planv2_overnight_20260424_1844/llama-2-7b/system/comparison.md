# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照

> 生成时间：2026-04-27 11:00
> 模型：Llama-2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090
> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照
> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak

## ctx = 512

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 38.94 ± 0.95 (p50 39.17) | 25.69 | 4090.6 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 28.78 ± 1.14 (p50 29.27) | 34.80 | 3888.1 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 28.83 ± 0.76 (p50 29.12) | 34.71 | 3888.1 | 128.0 |
| AWQ + Fused INT2 v2 | 34.44 ± 0.20 (p50 34.56) | 29.04 | 3981.8 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 33.20 ± 0.71 (p50 33.29) | 30.13 | 3989.8 | 128.0 |

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 37.67 ± 0.79 (p50 38.14) | 26.55 | 5026.4 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 25.15 ± 0.85 (p50 25.47) | 39.80 | 4214.9 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 25.05 ± 0.88 (p50 25.48) | 39.95 | 4214.9 | 128.0 |
| AWQ + Fused INT2 v2 | 32.74 ± 1.39 (p50 33.28) | 30.59 | 4674.4 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 32.40 ± 0.37 (p50 32.27) | 30.87 | 4706.4 | 128.0 |

## ctx = 4096

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 34.90 ± 1.80 (p50 35.67) | 28.72 | 6201.4 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 20.68 ± 0.08 (p50 20.71) | 48.37 | 4664.4 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 20.04 ± 0.50 (p50 20.22) | 49.93 | 4664.4 | 128.0 |
| AWQ + Fused INT2 v2 | 30.89 ± 1.25 (p50 31.44) | 32.42 | 5497.4 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 30.84 ± 0.99 (p50 31.23) | 32.45 | 5561.4 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 30.93 ± 0.91 (p50 31.26) | 32.36 | 8637.6 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 10.51 ± 0.03 (p50 10.50) | 95.18 | 5563.6 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 10.47 ± 0.02 (p50 10.46) | 95.53 | 5563.6 | 128.0 |
| AWQ + Fused INT2 v2 | 18.71 ± 0.01 (p50 18.71) | 53.45 | 7229.6 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 18.54 ± 0.01 (p50 18.54) | 53.94 | 7357.6 | 128.0 |

---

## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
| --- | --- | --- | --- |
| ctx=512 | +19.5% | +15.2% | -3.6% |
| ctx=2048 | +30.7% | +29.3% | -1.0% |
| ctx=4096 | +54.1% | +53.9% | -0.1% |
| ctx=8192 | +78.7% | +77.1% | -0.9% |

## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）

| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |
| --- | --- | --- |
| ctx=512 | +19.7% | +15.4% |
| ctx=2048 | +30.2% | +28.8% |
| ctx=4096 | +49.4% | +49.2% |
| ctx=8192 | +78.1% | +76.4% |

