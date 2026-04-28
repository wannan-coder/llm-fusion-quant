# Phase 6A.17b OOM boundary rerun

开始时间：2026-04-28 20:14:37

修复目标：Llama-2-7B (ctx=8192, bs=4)

策略：subprocess cold-start per config（消除 PyTorch allocator fragmentation）

## 进度

- [20:15:22] awq_fp16kv → UNKNOWN (45s)
- [20:21:08] awq_hqq_int2 → OK tps=11.74, peak=10959MB (346s)
- [20:24:43] awq_fused_int4_v2 → OK tps=20.77, peak=19671MB (215s)
- [20:28:11] awq_fused_adaptive_v2 → OK tps=21.63, peak=18135MB (208s)
- [20:31:37] awq_fused_int2_v2 → OK tps=21.93, peak=17623MB (206s)

## 完成时间：2026-04-28 20:31:37

ALL DONE
