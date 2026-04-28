# Phase 6A.10 PLAN_v2 主线 4 件事 + 第二/第三模型扩展 综合结果

> 生成时间：2026-04-24 20:07
> 这是接 RESULTS_OVERVIEW.md 的扩展，含本 overnight 跑出的全部新数据

## 各 Phase 状态

| Phase | 状态 | 说明 |
| --- | --- | --- |
| A Pareto | DONE |  |
| B Multi-ctx PPL Qwen2 | DONE |  |
| C Bitwidth ablation Qwen2 | FAILED | Phase C 失败 rc=1 |
| D Kernel breakdown Qwen2 | DONE |  |
| E Llama2-7B | DONE |  |
| F Llama-3-8B | DONE |  |

## 数据目录地图

| Phase | 目录 | 主要内容 |
| --- | --- | --- |
| A Pareto | `pareto/` | pareto_ctx2048_bs1.png + pareto_data.json |
| B 多 ctx PPL Qwen2 | `multi_ctx_ppl_qwen2-7b/` | PPL 矩阵 4 ctx × 4 配置 |
| C 位宽消融 Qwen2 | `bitwidth_ablation_qwen2-7b/` | INT4 层数 ∈ {0,4,7,12} 的 PPL |
| D Kernel breakdown | `kernel_breakdown_qwen2-7b/` | decode 阶段时间分解 |
| E Llama2-7B | `llama2-7b/` | {sensitivity, system, ppl, multi_ctx_ppl} |
| F Llama-3-8B | `llama-3-8b/` | {sensitivity, system, ppl, multi_ctx_ppl} |

## 数据快照（详见各子目录的 RESULTS_README.md / comparison.md）

（本 md 不内嵌全量表格，避免冗余。看具体数据请到对应目录）

- **A Pareto**: `pareto_ctx2048_bs1.png`
- **B Multi-ctx PPL Qwen2**: `RESULTS_README.md`, `comparison.md`
- **D Kernel breakdown Qwen2**: `RESULTS_README.md`, `comparison.md`

## 下一步建议

1. 检查 STATUS.md 的 FAILED 项，针对性修复后单独重跑该 phase
2. 综合 6A.5b + 6A.8b + 本目录所有 model 的数据，更新顶层 RESULTS_OVERVIEW.md
3. 准备论文初稿：核心数据 = Pareto 图 + 三模型一致的 Adaptive vs INT2 优势

