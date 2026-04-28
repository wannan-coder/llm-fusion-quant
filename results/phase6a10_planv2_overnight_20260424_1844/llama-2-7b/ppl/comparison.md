# Phase 6A.8b 结果：自回归 PPL with KV cache（v2 + KIVI-axis HQQ）

> 生成时间：2026-04-27 11:08
> 模型：Llama-2-7B AWQ | 单卡 RTX 4090 | 数据：wikitext-2 test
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
| AWQ + FP16 KV (DynamicCache) | 5.1308 | 1.635265 | +0.0% | -5.5% | -3.9% | 69.8s |
| AWQ + HQQ KV2 (axis=0, 旧 baseline) | 69.0585 | 4.234955 | +1246.0% | +1171.7% | +1193.8% | 98.9s |
| AWQ + HQQ KV2 (axis_key=1, V-style for both) | 5.4302 | 1.691967 | +5.8% | +0.0% | +1.7% | 99.7s |
| AWQ + Fused INT2 v2 (KIVI K-per-channel) | 5.3377 | 1.674787 | +4.0% | -1.7% | +0.0% | 80.7s |
| AWQ + Fused Adaptive 2.5-bit v2 | 5.3109 | 1.669753 | +3.5% | -2.2% | -0.5% | 81.7s |

> **结论**：⚠ Fused Adaptive 仅微弱占优 (0.5%)，统计上不显著
