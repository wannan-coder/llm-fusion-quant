# Phase 6A.8 结果：自回归 PPL with KV cache

> 生成时间：2026-04-24 17:17
> 模型：Qwen2-7B AWQ | 单卡 RTX 4090 | 数据：wikitext-2 test
> n_samples=20, prefix_len=1024, eval_len=128

## 协议
对每个 chunk（prefix_len + eval_len token），先 prefill prefix（cache 量化），
再逐 token forward eval_len 次，每步 attention 用量化 cache。
PPL = exp(mean NLL on eval_len tokens)。**PPL 越低越好。**

## 结果

| 配置 | PPL | mean NLL | vs FP16 KV (Δ%) | vs HQQ KV2 (Δ%) | vs Fused INT2 (Δ%) | 耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| AWQ + FP16 KV (DynamicCache) | 5.3162 | 1.670758 | +0.0% | -99.7% | -4.5% | 65.0s |
| AWQ + HQQ KV2 | 2073.5733 | 7.637029 | +38904.8% | +0.0% | +37139.6% | 89.7s |
| AWQ + Fused INT2 v2 (KIVI K-per-channel) | 5.5682 | 1.717065 | +4.7% | -99.7% | +0.0% | 74.0s |
| AWQ + Fused Adaptive 2.5-bit v2 | 5.45 | 1.695619 | +2.5% | -99.7% | -2.1% | 73.9s |

> **结论**：⚠ Fused Adaptive 仅微弱占优 (2.1%)，统计上不显著
