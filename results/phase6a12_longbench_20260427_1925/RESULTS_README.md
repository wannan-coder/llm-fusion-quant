# Phase 6A.12 LongBench 结果说明

## 作用

PLAN_v2 §5 必做的"任务级证据"。把质量评估从间接 PPL 升到直接 F1。

## 文件清单

| 文件 / 目录 | 内容 |
|---|---|
| `comparison.md` | **主结果**：3 模型 × 2 任务 × 3 配置的 F1 对比 + Δ% |
| `all_results.json` | 全部 raw 数据 |
| `<model>/<task>/<config>_results.json` | per-config 详细（含 per-sample prediction）|
| `RESULTS_README.md` | 本文件 |

## 怎么读

1. `comparison.md` 主表的关键列是 **"Δ Adaptive vs INT2"** —— 正数说明任务级 Adaptive
   优于均匀 INT2，与 PPL 主张一致
2. `all_results.json` 含 per-sample F1 / 预测文本，用于 paper 写作时挑案例
3. F1 < 0.1 的 case 通常说明模型不能解题（不是 KV 量化的锅），看 prediction 字段确认

## 与 PPL 的关系

PPL（autoregressive PPL with KV cache）是 token-level 间接指标。
F1 是任务级直接指标。两者一致 → 主张可信；两者不一致 → 论文需要解释。
