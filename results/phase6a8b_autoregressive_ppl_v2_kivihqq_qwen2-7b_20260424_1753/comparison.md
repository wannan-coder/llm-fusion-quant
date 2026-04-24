# Phase 6A.8b 结果：自回归 PPL with KV cache（v2 + KIVI-axis HQQ）

> 生成时间：2026-04-24 17:54
> 模型：Qwen2-7B AWQ | 单卡 RTX 4090 | 数据：wikitext-2 test
> n_samples=3, prefix_len=1024, eval_len=64
> baseline: HQQ axis=1 (V-style for both) — HQQ 后端在 transformers 里能跑的最佳配置
> 注：HQQ 不支持真正的 KIVI K-per-channel（详见 docs/phase6a9_pre_planv2_fixes.md）

## 协议
对每个 chunk（prefix_len + eval_len token），先 prefill prefix（cache 量化），
再逐 token forward eval_len 次，每步 attention 用量化 cache。
PPL = exp(mean NLL on eval_len tokens)。**PPL 越低越好。**

## 结果

| 配置 | PPL | mean NLL | vs FP16 KV (Δ%) | vs HQQ axis=1 (Δ%) | vs Fused INT2 v2 (Δ%) | 耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| AWQ + FP16 KV (DynamicCache) | 8.0265 | 2.082743 | +0.0% | -100.0% | -6.2% | 6.1s |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 1163.2892 | 7.059007 | +14393.1% | -97.6% | +13500.8% | 7.6s |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 47758.4192 | 10.773911 | +594909.3% | +0.0% | +558275.6% | 8.2s |
| AWQ + Fused INT2 v2 (KIVI K-per-channel) | 8.5531 | 2.146291 | +6.6% | -100.0% | +0.0% | 5.9s |
| AWQ + Fused Adaptive 2.5-bit v2 | 8.44 | 2.132979 | +5.2% | -100.0% | -1.3% | 5.9s |

> **结论**：⚠ Fused Adaptive 仅微弱占优 (1.3%)，统计上不显著
