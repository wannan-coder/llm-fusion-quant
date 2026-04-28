# Phase 6A.17b vs 6A.17 OOM 边界对比（Llama-2-7B, ctx=8192, bs=4）

> 生成时间：2026-04-28 20:31
> 修复策略：subprocess cold-start per config

## tps 对比

| Config | 6A.17 (污染同进程) | **6A.17b (cold-start)** | Δ |
| --- | --- | --- | --- |
| awq_fp16kv | — | — | — |
| awq_hqq_int2 | 11.79 tps | **11.74 tps** | 已 OK，复测 |
| awq_fused_int4_v2 | — | **20.77 tps** | — |
| awq_fused_adaptive_v2 | 21.57 tps | **21.63 tps** | 已 OK，复测 |
| awq_fused_int2_v2 | — | **21.93 tps** | — |

## 解读

- **fixed (OOM → OK)** 列说明 fragmentation 是真因
- **真 OOM** 说明该配置确实超显存（FP16 KV 在 ctx=8192 bs=4 下理论 17 GB KV cache，必 OOM）
- 详细分析见 [`docs/phase6a17b_oom_fragmentation_fix.md`](../../docs/phase6a17b_oom_fragmentation_fix.md)

