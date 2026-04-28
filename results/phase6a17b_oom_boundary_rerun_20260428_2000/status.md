# Phase 6A.17b OOM boundary rerun

开始时间：2026-04-28 20:00:41

修复目标：Llama-2-7B (ctx=8192, bs=4)

策略：subprocess cold-start per config（消除 PyTorch allocator fragmentation）

## 进度

- [20:01:25] awq_fp16kv → UNKNOWN (44s)
- [20:07:13] awq_hqq_int2 → OK tps=11.73, peak=10959MB (347s)
- [20:07:58] awq_fused_int4_v2 → UNKNOWN (46s)
- [20:09:32] awq_fused_adaptive_v2 → UNKNOWN (93s)
- [20:12:57] awq_fused_int2_v2 → OK tps=21.86, peak=17623MB (205s)

## 完成时间：2026-04-28 20:12:57

ALL DONE
