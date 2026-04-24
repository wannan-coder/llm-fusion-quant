# Phase 6A.5 单卡修复结果

> 生成时间：2026-04-24 16:28
> 模型：Qwen2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090
> 修复点：单卡 / min_new_tokens 强制等长 / n_runs=5 mean±std / 单次 reset peak

## ctx = 512

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 42.50 ± 1.66 (p50 43.40) | 23.56 | 5471.3 | 128.0 |
| AWQ + HQQ KV2 (baseline) | 32.91 ± 0.47 (p50 33.09) | 30.39 | 5448.2 | 128.0 |
| AWQ + Fused INT2 | 38.67 ± 1.17 (p50 39.17) | 25.88 | 5449.1 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit | 38.81 ± 0.85 (p50 39.16) | 25.78 | 5449.8 | 128.0 |

## ctx = 2048

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 40.11 ± 2.55 (p50 41.71) | 25.02 | 5822.7 | 128.0 |
| AWQ + HQQ KV2 (baseline) | 31.68 ± 1.47 (p50 32.40) | 31.62 | 5725.4 | 128.0 |
| AWQ + Fused INT2 | 37.03 ± 1.52 (p50 37.72) | 27.04 | 5725.9 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit | 37.82 ± 0.58 (p50 38.04) | 26.44 | 5728.9 | 128.0 |

## ctx = 4096

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 38.83 ± 1.09 (p50 39.24) | 25.77 | 6159.3 | 128.0 |
| AWQ + HQQ KV2 (baseline) | 30.27 ± 0.82 (p50 30.63) | 33.05 | 5966.5 | 128.0 |
| AWQ + Fused INT2 | 35.70 ± 0.44 (p50 35.52) | 28.02 | 5966.5 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit | 35.00 ± 1.51 (p50 35.59) | 28.62 | 5973.5 | 128.0 |

## ctx = 8192

| 配置 | tps (mean ± std) | ms/tok | peak MB | actual_tokens |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV | 34.23 ± 0.32 (p50 34.32) | 29.22 | 6941.6 | 128.0 |
| AWQ + HQQ KV2 (baseline) | 26.85 ± 0.88 (p50 27.19) | 37.27 | 6559.7 | 128.0 |
| AWQ + Fused INT2 | 31.11 ± 0.61 (p50 31.41) | 32.16 | 6559.7 | 128.0 |
| AWQ + Fused Adaptive 2.5-bit | 31.05 ± 1.02 (p50 31.49) | 32.23 | 6573.9 | 128.0 |

---

## 相对 HQQ KV2 baseline 的提升

| ctx | Fused INT2 tps gain | Fused Adaptive tps gain | Fused Adaptive vs Fused INT2 (系统开销差) |
| --- | --- | --- | --- |
| ctx=512 | +17.5% | +17.9% | +0.4% |
| ctx=2048 | +16.9% | +19.4% | +2.1% |
| ctx=4096 | +17.9% | +15.6% | -2.0% |
| ctx=8192 | +15.8% | +15.6% | -0.2% |

