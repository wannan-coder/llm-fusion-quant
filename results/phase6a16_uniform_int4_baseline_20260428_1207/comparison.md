# Phase 6A.16 Uniform INT4 baseline 对比

> 生成时间：2026-04-28 12:13
> 协议：autoregressive PPL with KV cache（n=20, prefix=1024, eval=128, 与 6A.8b 一致）
>       系统侧：ctx=2048 bs=1, n_runs=5（与 6A.5b 一致）

## 5 配置 PPL 对比

| 模型 | FP16 KV | **Uniform INT4 v2 (新)** | Fused Adaptive 2.5-bit | Fused INT2 v2 | INT4 vs Adaptive Δ |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | 5.3160 | **5.3303** | 5.4498 | 5.5667 | -2.19% |
| Llama-2-7B | 5.1308 | **5.1264** | 5.3109 | 5.3377 | -3.47% |
| Llama-3-8B | 6.2352 | **6.2716** | 6.6327 | 6.7998 | -5.44% |

## 系统侧对比（ctx=2048 bs=1）

| 模型 | FP16 KV tps | **Uniform INT4 v2 tps (新)** | Adaptive tps | INT2 tps | INT4 vs Adaptive Δ |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | 42.12 | **36.96** | 36.88 | 37.09 | +0.21% |
| Llama-2-7B | 37.67 | **34.08** | 32.40 | 32.74 | +5.20% |
| Llama-3-8B | 39.41 | **33.18** | 32.95 | 33.02 | +0.70% |

## 关键判断

**问题**：审稿人最可能问 "Adaptive 2.5-bit 和 Uniform INT4 怎么比？INT4 多 1.5-bit 预算应该质量更好。"

**回答（基于本数据）**：
- 看 "INT4 vs Adaptive" Δ 列
- 如果 INT4 PPL 略低于 Adaptive（−0.5 ~ −2%）但**显存多 60%**：Adaptive 是 (memory, quality) Pareto 拐点 ✓
- 如果 INT4 PPL 显著低于 Adaptive（< −5%）：论文叙事弱化，要承认 "INT4 是质量优先选项，Adaptive 是存储优先选项"

## 论文 §叙事影响

见 `RESULTS_OVERVIEW.md` 详细分析。

