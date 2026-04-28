# Phase 6A.13 Residual + Group size 消融

> 生成时间：2026-04-27 20:06
> 配置：Adaptive 2.5-bit + 自回归 PPL with KV cache
> n_samples=15, prefix=1024, eval=128

## 1. Residual length 扫描（固定 group_size=64）

| 模型 | r=0 | r=64 | r=128 | r=256 | 最优 r |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | 5.4091 | 5.3095 | 5.2785 | 5.2782 | 256 |
| Llama-2-7B | 5.1723 | 5.1064 | 5.0806 | 5.0813 | 128 |
| Llama-3-8B | 6.1048 | 5.9066 | 5.8898 | 5.8901 | 128 |

## 2. Group size 扫描（固定 residual_length=128）

| 模型 | g=32 | g=64 | g=128 | 最优 g |
| --- | --- | --- | --- | --- |
| Qwen2-7B | 5.2541 | 5.2778 | 5.3819 | 32 |
| Llama-2-7B | 5.0045 | 5.0813 | 5.0648 | 32 |
| Llama-3-8B | 5.8238 | 5.8901 | 6.1171 | 32 |

## 解读

**Residual length:**
- r=0：完全无 FP16 残差，所有 token 立刻量化 → 最严苛精度场景
- r=64/128/256：保留最近 r 个 FP16 token，量化误差不影响近期 attention
- 理论上 r 越大质量越好，但残差买内存（per-token 多保 4 bytes × ctx）
- 论文卖点：找出 PPL 边际收益拐点（KIVI 默认 r=128 是否最优？）

**Group size:**
- g=32：组小 → 每组 scale 更精确，但 scale/zero 存储开销 2× （vs g=64）
- g=128：组大 → scale 包含更多 outlier 影响，质量略降
- 论文卖点：g=64 是否质量与开销折中？

