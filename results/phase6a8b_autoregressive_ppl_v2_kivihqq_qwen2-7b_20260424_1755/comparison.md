# Phase 6A.8b 结果：自回归 PPL with KV cache（v2 + KIVI-axis HQQ）

> 生成时间：2026-04-24 18:02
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
| AWQ + FP16 KV (DynamicCache) | 5.316 | 1.67072 | +0.0% | -100.0% | -4.5% | 67.8s |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 2076.3245 | 7.638355 | +38958.0% | -95.9% | +37199.0% | 93.1s |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 50883.362 | 10.837291 | +957073.9% | +0.0% | +913966.9% | 92.9s |
| AWQ + Fused INT2 v2 (KIVI K-per-channel) | 5.5667 | 1.716811 | +4.7% | -100.0% | +0.0% | 76.8s |
| AWQ + Fused Adaptive 2.5-bit v2 | 5.4498 | 1.695587 | +2.5% | -100.0% | -2.1% | 76.9s |

> **结论**：⚠ Fused Adaptive 仅微弱占优 (2.1%)，统计上不显著
