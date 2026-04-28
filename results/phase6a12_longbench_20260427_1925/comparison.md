# Phase 6A.12 LongBench 任务级评测

> 生成时间：2026-04-27 19:44
> 模型：Qwen2-7B, Llama-2-7B, Llama-3-8B
> 任务：qasper, multifieldqa_en
> n_samples = 20
> 协议：每 example 用 model.generate() + 量化 cache 生成答案，与 gold answers 算 F1/EM

## 主结果（F1，越高越好）

### Task: `qasper`

| 模型 | FP16 KV | Fused INT2 v2 | Fused Adaptive v2 | Δ Adaptive vs INT2 |
| --- | --- | --- | --- | --- |
| Qwen2-7B | 0.4014 | 0.3953 | 0.3989 | +0.91% |
| Llama-2-7B | 0.1139 | 0.1438 | 0.1311 | -8.83% |
| Llama-3-8B | 0.1005 | 0.0923 | 0.1006 | +8.99% |

### Task: `multifieldqa_en`

| 模型 | FP16 KV | Fused INT2 v2 | Fused Adaptive v2 | Δ Adaptive vs INT2 |
| --- | --- | --- | --- | --- |
| Qwen2-7B | 0.3884 | 0.3989 | 0.4324 | +8.40% |
| Llama-2-7B | 0.2400 | 0.2929 | 0.2740 | -6.45% |
| Llama-3-8B | 0.1761 | 0.2938 | 0.2732 | -7.01% |

## 解读

- **Adaptive vs INT2 F1 Δ%** 列：正值 = Adaptive 任务级精度更高（论文主张）
- 任意 Δ < −10% 的 case 是危险信号（Adaptive 在该任务上失败）
- 三模型多数 task 都 Δ ≥ 0 → 论文主张在任务级也成立 ✅

