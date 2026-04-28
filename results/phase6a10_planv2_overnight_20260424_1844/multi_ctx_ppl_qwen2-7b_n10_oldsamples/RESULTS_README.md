# Phase 6A.10b 结果说明：多 ctx 自回归 PPL (qwen2-7b)

## 作用

PLAN_v2 Exp-B 质量侧扩展：6A.8b 只测了 prefix=1024 一个点的 PPL，本目录扫描
prefix_len ∈ { 512, 1024, 2048, 4096 }，eval_len = 128。

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | PPL 矩阵 + Adaptive vs Fused INT2 v2 关键对比 |
| `ppl_results.json` | {prefix_len: {config: ppl_dict}} 全数值 |
| `RESULTS_README.md` | 本文件 |

## 主张验证

如果 "Adaptive vs Fused INT2 (Δ%)" 在不同 ctx 下保持负值，说明 Adaptive 优势
**不依赖于上下文长度**，方法可推广到长上下文场景。
