# Phase 6A.10b 多 ctx 自回归 PPL（llama-3-8b）

> 生成时间：2026-04-24 20:07
> 模型：llama-3-8b | 单卡 | wikitext-2 test
> n_samples=8, eval_len=128

## PPL 矩阵

| ctx (prefix_len) | FP16 KV | HQQ axis=1 | Fused INT2 v2 | Fused Adaptive v2 |
| --- | --- | --- | --- | --- |
| 512 | 8.062 | 9.332 | 8.666 | 8.479 |
| 1024 | 5.975 | 6.756 | 6.324 | 6.182 |
| 2048 | 7.188 | 8.389 | 7.894 | 7.722 |

## Adaptive vs Fused INT2 v2（关键对比）

| ctx | Fused INT2 PPL | Fused Adaptive PPL | Δ% (Adaptive lower better) |
| --- | --- | --- | --- |
| 512 | 8.666 | 8.479 | -2.15% |
| 1024 | 6.324 | 6.182 | -2.23% |
| 2048 | 7.894 | 7.722 | -2.18% |

