# Phase 6A.10b 多 ctx 自回归 PPL（qwen2-7b）

> 生成时间：2026-04-24 18:54
> 模型：qwen2-7b | 单卡 | wikitext-2 test
> n_samples=10, eval_len=128

## PPL 矩阵

| ctx (prefix_len) | FP16 KV | HQQ axis=1 | Fused INT2 v2 | Fused Adaptive v2 |
| --- | --- | --- | --- | --- |
| 512 | 8.908 | 46395.916 | 9.413 | 9.210 |
| 1024 | 5.948 | 53829.032 | 6.233 | 6.125 |
| 2048 | 5.779 | 16688.883 | 6.058 | 5.997 |
| 4096 | 4.673 | 6681.777 | 4.938 | 4.804 |

## Adaptive vs Fused INT2 v2（关键对比）

| ctx | Fused INT2 PPL | Fused Adaptive PPL | Δ% (Adaptive lower better) |
| --- | --- | --- | --- |
| 512 | 9.413 | 9.210 | -2.16% |
| 1024 | 6.233 | 6.125 | -1.73% |
| 2048 | 6.058 | 5.997 | -1.01% |
| 4096 | 4.938 | 4.804 | -2.72% |

