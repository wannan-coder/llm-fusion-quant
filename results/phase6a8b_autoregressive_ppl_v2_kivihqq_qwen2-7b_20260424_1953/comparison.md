# Phase 6A.8b 结果：自回归 PPL with KV cache（v2 + KIVI-axis HQQ）

> 生成时间：2026-04-24 20:00
> 模型：Qwen2-7B AWQ | 单卡 RTX 4090 | 数据：wikitext-2 test
> n_samples=20, prefix_len=1024, eval_len=128
> baseline: HQQ axis=1 (V-style for both) — HQQ 后端在 transformers 里能跑的最佳配置
> 注：HQQ 不支持真正的 KIVI K-per-channel（详见 docs/phase6a9_pre_planv2_fixes.md）

## 协议
对每个 chunk（prefix_len + eval_len token），先 prefill prefix（cache 量化），
再逐 token forward eval_len 次，每步 attention 用量化 cache。
PPL = exp(mean NLL on eval_len tokens)。**PPL 越低越好。**

## 结果

| 配置 | PPL | mean NLL | vs FP16 KV (Δ%) | vs HQQ axis=1 (Δ%) | vs Fused INT2 v2 (Δ%) | 耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| AWQ + FP16 KV (DynamicCache) | 6.2352 | 1.830207 | +0.0% | -13.4% | -8.3% | 70.0s |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 102.1156 | 4.626106 | +1537.7% | +1317.7% | +1401.8% | 95.4s |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 7.203 | 1.974504 | +15.5% | +0.0% | +5.9% | 95.1s |
| AWQ + Fused INT2 v2 (KIVI K-per-channel) | 6.7996 | 1.91687 | +9.1% | -5.6% | +0.0% | 79.5s |
| AWQ + Fused Adaptive 2.5-bit v2 | 6.6326 | 1.89199 | +6.4% | -7.9% | -2.5% | 80.1s |

> **结论**：⚠ Fused Adaptive 仅微弱占优 (2.5%)，统计上不显著
