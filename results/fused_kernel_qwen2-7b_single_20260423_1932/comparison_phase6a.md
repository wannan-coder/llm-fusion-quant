# Phase 6A 结果：Triton Fused KV Kernel vs QuantizedCache 对比

> 实验日期：2026-04-23
> 模型：Qwen2-7B（AWQ W4A16 权重，单卡 RTX 4090）
> 指标：decode tokens/s（↑ 越高越好）

---

## Decode 吞吐（tokens/s）

| 配置 | ctx=512 | ctx=4096 | ctx=8192 |
| --- | --- | --- | --- |
| AWQ + QuantizedCache（HQQ Python） | 25.4 | 23.1 | 20.8 |
| AWQ + Fused INT2（Triton） | 28.4 | 27.4 | 24.8 |
| AWQ + Adaptive Fused（Triton 2.5 bit） | 27.9 | 27.5 | 24.7 |

---

## Fused Kernel 速度提升（vs QuantizedCache HQQ）

**Fused INT2**: ctx=512: 1.12×  ctx=4096: 1.18×  ctx=8192: 1.20×
**Adaptive Fused**: ctx=512: 1.10×  ctx=4096: 1.19×  ctx=8192: 1.19×

---

## 关键文件

| 文件 | 内容 |
| --- | --- |
| `quantization/kivi/fused_attention.py` | Triton pack/unpack kernel + SimpleQuantizedKVCache |
| `quantization/kivi/patch.py` | patch_model_for_fused_kv / patch_model_for_adaptive_fused_kv |
| `experiments/step6a_fused_kernel.py` | 本 benchmark 脚本 |
