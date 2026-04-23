# Phase 5D 结果：自回归 PPL 对比

> 自回归 PPL：prefill context_len token 建立 KV cache，
> 再逐 token 步进 eval_len token 计算 NLL，量化误差在序列内真实累积。
> 与 teacher-forcing PPL 不同，本指标能区分不同 KV 量化方案的精度差异。

## context_len = 512

| 方法 | 自回归 PPL | vs FP16 | vs W4+KV2 |
|---|---|---|---|
| W4+自适应 KV（2.5 bit，本方案） | 405.9891 | — | +15.5629 |
| W4+KV2（均匀 INT2，Phase 4 基线） | 390.4262 | — | +0.0000 |

> **结论**：❌ 自适应 KV PPL (405.9891) 未优于均匀 INT2 (390.4262)，差值=-15.5629。
