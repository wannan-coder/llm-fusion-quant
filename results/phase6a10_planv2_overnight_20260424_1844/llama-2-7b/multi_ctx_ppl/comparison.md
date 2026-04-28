# Phase 6A.10b 多 ctx 自回归 PPL（llama-2-7b）

> 生成时间：2026-04-24 19:32
> 模型：llama-2-7b | 单卡 | wikitext-2 test
> n_samples=8, eval_len=128

## PPL 矩阵

| ctx (prefix_len) | FP16 KV | HQQ axis=1 | Fused INT2 v2 | Fused Adaptive v2 |
| --- | --- | --- | --- | --- |
| 512 | 5.703 | 6.130 | 6.045 | 5.982 |
| 1024 | 5.731 | 5.999 | 5.984 | 5.975 |
| 2048 | 4.893 | 5.194 | 5.053 | 5.022 |

## Adaptive vs Fused INT2 v2（关键对比）

| ctx | Fused INT2 PPL | Fused Adaptive PPL | Δ% (Adaptive lower better) |
| --- | --- | --- | --- |
| 512 | 6.045 | 5.982 | -1.04% |
| 1024 | 5.984 | 5.975 | -0.14% |
| 2048 | 5.053 | 5.022 | -0.60% |

