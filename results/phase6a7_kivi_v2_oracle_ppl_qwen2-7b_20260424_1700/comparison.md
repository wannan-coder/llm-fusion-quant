# Phase 6A.7 结果：Fused KIVI v2 的 Oracle PPL 评测

> 生成时间：2026-04-24 17:02
> 模型：Qwen2-7B AWQ | 单卡 RTX 4090 | 数据：wikitext-2 test
> n_samples=3  gen_len=128  强制 min_new_tokens=gen_len

## 评分约定
- **Generator**：AWQ + 各种 KV cache 配置（4 个）
- **Oracle**：AWQ + DynamicCache（FP16 KV，无 KV 量化）
- Oracle PPL 越低 → 生成 token 越接近 AWQ 自然分布 → KV 量化噪声越小

## context = 2048

| 配置 | Oracle PPL | vs FP16 KV (Δ) | vs HQQ KV2 (Δ%) | vs Fused INT2 (Δ%) |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV (oracle 自身 ≈ 下界) | 2.6441 | +0.000 | -88.1% | +52.3% |
| AWQ + HQQ KV2 (Phase 4 baseline) | 22.1995 | +19.555 | +0.0% | +1179.0% |
| AWQ + Fused INT2 v2 (KIVI K-per-channel) | 1.7357 | -0.908 | -92.2% | +0.0% |
| AWQ + Fused Adaptive 2.5-bit v2 (本论文方法) | 2.2864 | -0.358 | -89.7% | +31.7% |

> **结论 ctx=2048**：❌ Fused Adaptive PPL (2.2864) 未优于 Fused INT2 (1.7357)，主张不成立
