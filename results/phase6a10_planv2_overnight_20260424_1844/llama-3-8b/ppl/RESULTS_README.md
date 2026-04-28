# 结果目录说明：Phase 6A.8 自回归 PPL with KV cache

> 实验：用真正能反映 KV 量化质量的 PPL 协议（每步 attention 用量化 cache），
> 验证 v2 fused kernel + adaptive 策略是否成立。
> n_samples=20, prefix_len=1024, eval_len=128

## 文件清单

| 文件 | 用途 |
|---|---|
| `comparison.md` | **主结果**：4 配置 PPL 对比 + 与 Fused INT2 相对差 + 自动判定 |
| `ppl_results.json` | 全部数值（PPL / NLL / per-sample PPL / 耗时）|
| `RESULTS_README.md` | 本文件 |

## 怎么读

1. 看 `comparison.md` 的 **"vs Fused INT2 (Δ%)"** 列：
   - Fused Adaptive 应为负数（PPL 更低 = 更好）
   - 负数 ≥ 25% → ✅ 论文主线闭合
   - 负数 5–25% → ✓ 主张成立但增益偏小
   - 接近 0 或正 → 重新设计 adaptive 策略
2. 看 **"vs FP16 KV (Δ%)"** 列：所有量化配置应是正数（量化只增不减 PPL）
3. 看 **"vs HQQ KV2 (Δ%)"** 列：Fused 配置应优于 HQQ（Fused KIVI v2 实现正确，HQQ 是同位宽对照）

## 与其他实验的关系

| 实验 | 协议 | 测量目标 |
|---|---|---|
| `eval/run_ppl.py`（chunked teacher-forcing）| 一次 forward 整个 chunk | 权重量化（不测 KV）|
| `step6a6/6a7`（oracle PPL）| 各配置生成自己的延续，oracle 打分 | 生成风格偏差 |
| **`step6a8`（本目录，autoregressive PPL）** | 每步用量化 cache forward 一个 token | **直接测 KV 量化** |

这是论文最标准、最不可争议的 KV 量化质量指标。
