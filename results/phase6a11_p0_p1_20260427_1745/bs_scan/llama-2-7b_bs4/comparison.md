# Phase 6A.5b 单卡 v2 + KIVI HQQ 系统对照

> 生成时间：2026-04-27 18:18
> 模型：Llama-2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090
> Fused 配置：v2 KIVI K-per-channel | HQQ：axis=0（旧）vs axis_key=-2（KIVI 标准）双对照
> 测量协议：min_new_tokens 强制等长 / n_runs=5 mean±std / 每次 generate 前 reset peak

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 125.92 ± 5.21 (p50 128.18) | 31.81 | 8637.6 | 128.0 |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 43.64 ± 0.08 (p50 43.62) | 91.65 | 5563.6 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 41.82 ± 0.09 (p50 41.78) | 95.64 | 5563.6 | 128.0 |
| AWQ + Fused INT2 v2 | 76.56 ± 0.07 (p50 76.56) | 52.24 | 7229.6 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | 75.97 ± 0.06 (p50 75.99) | 52.65 | 7357.6 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | OOM | — | — | — |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 11.75 ± 0.01 (p50 11.75) | 340.47 | 10958.7 | 128.0 |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 11.18 ± 0.01 (p50 11.18) | 357.73 | 10958.7 | 128.0 |
| AWQ + Fused INT2 v2 | 21.86 ± 0.01 (p50 21.86) | 182.99 | 17622.7 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit v2 | OOM | — | — | — |

---

## 主线对照：Fused v2 vs HQQ axis=1（V-style baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
| --- | --- | --- | --- |
| ctx=2048 | +83.1% | +81.7% | -0.8% |
| ctx=8192 | +95.5% | — | — |

## 副线对照：Fused v2 vs HQQ axis=0（旧 baseline，与 6A.5 比较）

| ctx | Fused INT2 v2 vs HQQ axis=0 tps | Fused Adaptive v2 vs HQQ axis=0 tps |
| --- | --- | --- |
| ctx=2048 | +75.4% | +74.1% |
| ctx=8192 | +86.1% | — |

