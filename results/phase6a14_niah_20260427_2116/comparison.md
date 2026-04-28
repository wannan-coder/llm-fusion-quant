# Phase 6A.14 Needle-in-a-Haystack 任务级评测

> 生成时间：2026-04-28 00:08
> 模型：Qwen2-7B, Llama-2-7B, Llama-3-8B
> needle depths：[0.1, 0.25, 0.5, 0.75, 0.9]
> 协议：每 (ctx, depth) cell 跑 3 个 needle，accuracy = 命中率

## 整体 accuracy（全 ctx × depth × 3 needles 平均）

| 模型 | FP16 KV | Fused INT2 v2 | Fused Adaptive v2 | Δ Adaptive vs INT2 |
| --- | --- | --- | --- | --- |
| Qwen2-7B | 1.0000 | 0.9833 | 1.0000 | +0.0167 (+1.7%) |
| Llama-2-7B | 0.9778 | 0.9556 | 0.9556 | +0.0000 (+0.0%) |
| Llama-3-8B | 0.9833 | 0.9833 | 0.9833 | +0.0000 (+0.0%) |

## 按 ctx 长度的 accuracy（depth 平均）

### Qwen2-7B

| 配置 | ctx=1024 | ctx=2048 | ctx=4096 | ctx=8192 |
| --- | --- | --- | --- | --- |
| FP16 KV | 1.000 | 1.000 | 1.000 | 1.000 |
| Fused INT2 v2 | 1.000 | 0.933 | 1.000 | 1.000 |
| Fused Adaptive v2 | 1.000 | 1.000 | 1.000 | 1.000 |

### Llama-2-7B

| 配置 | ctx=1024 | ctx=2048 | ctx=3500 |
| --- | --- | --- | --- |
| FP16 KV | 1.000 | 0.933 | 1.000 |
| Fused INT2 v2 | 0.933 | 0.933 | 1.000 |
| Fused Adaptive v2 | 0.933 | 0.933 | 1.000 |

### Llama-3-8B

| 配置 | ctx=1024 | ctx=2048 | ctx=4096 | ctx=7000 |
| --- | --- | --- | --- | --- |
| FP16 KV | 1.000 | 1.000 | 1.000 | 0.933 |
| Fused INT2 v2 | 1.000 | 1.000 | 1.000 | 0.933 |
| Fused Adaptive v2 | 1.000 | 1.000 | 1.000 | 0.933 |

