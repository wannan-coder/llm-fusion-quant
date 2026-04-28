# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照

> 生成时间：2026-04-27 17:55
> 模型：Qwen2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090
> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照
> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 131.30 ± 5.59 (p50 133.54) | 30.51 | 6937.7 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 99.77 ± 3.16 (p50 100.61) | 40.13 | 6550.8 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 99.09 ± 3.15 (p50 100.53) | 40.40 | 6550.8 | 128.0 |
| AWQ + Fused INT2 v2 | 118.96 ± 2.74 (p50 120.02) | 33.64 | 6774.8 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 119.03 ± 2.43 (p50 119.87) | 33.62 | 6788.8 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 75.58 ± 1.76 (p50 75.52) | 52.95 | 11630.8 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 57.70 ± 1.20 (p50 58.15) | 69.35 | 10110.0 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 57.41 ± 0.51 (p50 57.53) | 69.67 | 10109.9 | 128.0 |
| AWQ + Fused INT2 v2 | 71.35 ± 0.94 (p50 71.78) | 56.07 | 11005.9 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 70.86 ± 1.15 (p50 71.47) | 56.46 | 11061.9 | 128.0 |

---

## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
| --- | --- | --- | --- |
| ctx=2048 | +20.0% | +20.1% | +0.1% |
| ctx=8192 | +24.3% | +23.4% | -0.7% |

## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）

| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |
| --- | --- | --- |
| ctx=2048 | +19.2% | +19.3% |
| ctx=8192 | +23.7% | +22.8% |

