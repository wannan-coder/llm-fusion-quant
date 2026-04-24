# Phase 6A.6 结果：Fused Adaptive 的 Oracle PPL 评测

> 生成时间：2026-04-24 16:45
> 模型：Qwen2-7B AWQ | 单卡 RTX 4090 | 数据：wikitext-2 test
> n_samples=3  gen_len=128  强制 min_new_tokens=gen_len

## 评分约定
- **Generator**：AWQ + 各种 KV cache 配置（4 个）
- **Oracle**：AWQ + DynamicCache（FP16 KV，无 KV 量化）
- Oracle PPL 越低 → 生成 token 越接近 AWQ 自然分布 → KV 量化噪声越小

## context = 2048

| 配置 | Oracle PPL | vs FP16 KV (Δ) | vs HQQ KV2 (Δ%) | vs Fused INT2 (Δ%) |
| --- | --- | --- | --- | --- |
| AWQ + FP16 KV (oracle 自身 ≈ 下界) | 2.7313 | +0.000 | -91.1% | -99.8% |
| AWQ + HQQ KV2 (Phase 4 baseline) | 30.5953 | +27.864 | +0.0% | -97.2% |
| AWQ + Fused INT2 (Triton, 均匀 2-bit) | 1094.9037 | +1092.172 | +3478.7% | +0.0% |
| AWQ + Fused Adaptive 2.5-bit (本论文方法) | 1797.9489 | +1795.218 | +5776.6% | +64.2% |

> **结论 ctx=2048**：❌ Fused Adaptive PPL (1797.9489) 未优于 Fused INT2 (1094.9037)，主张不成立
