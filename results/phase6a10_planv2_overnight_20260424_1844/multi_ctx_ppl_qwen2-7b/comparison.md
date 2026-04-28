# Phase 6A.10b 多 ctx 自回归 PPL（qwen2-7b）

> 生成时间：2026-04-27 12:00
> 模型：qwen2-7b | 单卡 | wikitext-2 test
> n_samples=30, eval_len=128

## PPL 矩阵

| ctx (prefix_len) | FP16 KV | HQQ axis=1 | Fused INT2 v2 | Fused Adaptive v2 |
| --- | --- | --- | --- | --- |
| 512 | 6.743 | 40059.019 | 7.105 | 6.963 |
| 1024 | 6.382 | 49097.863 | 6.739 | 6.580 |
| 2048 | 6.857 | 18742.517 | 7.215 | 7.086 |
| 4096 | 5.242 | 7522.528 | 5.448 | 5.352 |

## Adaptive vs Fused INT2 v2（关键对比）

| ctx | Fused INT2 PPL | Fused Adaptive PPL | Δ% (Adaptive lower better) |
| --- | --- | --- | --- |
| 512 | 7.105 | 6.963 | -1.99% |
| 1024 | 6.739 | 6.580 | -2.36% |
| 2048 | 7.215 | 7.086 | -1.78% |
| 4096 | 5.448 | 5.352 | -1.76% |

