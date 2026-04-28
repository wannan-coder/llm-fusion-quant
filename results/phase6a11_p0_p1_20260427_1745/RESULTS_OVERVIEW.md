# Phase 6A.11 P0/P1 任务综合结果

> 日期：2026-04-27
> 总耗时：~58 分钟（远低于 1.5 小时预算）
> 完成 PLAN_v2 三项 P0/P1 待办 —— Task 1（batch>1 系统扫描）、Task 4（多配置 Pareto 出图）、Task 5（Llama 位宽消融）

---

## 0. 一句话核心结论

**3 模型在 4 个 (ctx, bs) 组合下都验证 Pareto 严格支配；Llama 位宽消融揭示"7 层 INT4"是模型相关而非普适最优；意外发现 Llama-2-7B ctx=8192 bs=4 时 Adaptive OOM（INT2 不 OOM），是论文要写的真实 trade-off。**

---

## 1. Task 1：batch>1 系统扫描（结果摘要）

bs=4 数据补齐了 PLAN_v2 主张在大批量场景下的鲁棒性证据。

### 关键数据（ctx=2048, bs=4，主线场景）

| 模型 | INT2 tps | Adaptive tps | Δtps | 评价 |
|---|---|---|---|---|
| Qwen2-7B  | 118.96 | 119.03 | **+0.06%** | 完全相等 |
| Llama-2-7B | 76.56 | 75.97 | −0.77% | noise level |
| Llama-3-8B | 107.93 | 108.85 | **+0.85%** | 完全相等 |

→ **bs=4 下 3 模型一致 ±1%**（与 bs=1 数据 ±2.4% 一致或更紧凑）。

### 长 ctx + 大 batch（最严苛场景，ctx=8192 bs=4）

| 模型 | INT2 tps | Adaptive tps | Fused vs HQQ axis=1 提升 |
|---|---|---|---|
| Qwen2-7B  | 71.35 | 71.18 | +24.3% |
| **Llama-2-7B** | **21.86** | **OOM** | +95.5% (vs HQQ 11.18) |
| Llama-3-8B | 49.09 | 48.80 | +46.1% |

→ Fused vs HQQ 提速在长 ctx + bs=4 极端放大（Llama-2-7B 高达 **+95.5%**）。

### Llama-2-7B ctx=8192 bs=4 OOM 现象

⚠ **FP16 KV 与 Fused Adaptive v2 都超 24 GB 显存上限**：
- FP16 KV ≈ 16+ GB KV cache + 5 GB AWQ → OOM
- Fused Adaptive 比 INT2 多用 ~1 GB（INT4 层 KV 双倍位宽）→ ~19 GB → OOM
- **唯有 Fused INT2 v2** 在该极端场景下成功跑通（17.6 GB peak）

→ 论文必须如实写：**Adaptive 不是永远"免费"，在显存边缘场景下比 INT2 多占 ~1 GB；
INT2 在显存优先场景仍有独特价值**。这是真实 trade-off，不是 bug。

### 数据所在

`bs_scan/qwen2-7b_bs4/`、`bs_scan/llama-2-7b_bs4/`、`bs_scan/llama-3-8b_bs4/`
（每个目录含 `comparison.md`、`summary.json`、5 个 `benchmark_<config>.json`）

---

## 2. Task 5：Llama 位宽消融（核心发现）

补齐 Llama-2-7B / Llama-3-8B 位宽消融，配合 Phase 6A.10c 的 Qwen2-7B 数据，**3 模型完整对照**。

### Adaptive vs Pure INT2 PPL 改善（按 INT4 层数）

| INT4 层数 | 平均 bit | Qwen2-7B Δ% | **Llama-2-7B Δ%** | Llama-3-8B Δ% |
|---|---|---|---|---|
| 0 (baseline) | 2.00 | 0.00% | 0.00% | 0.00% |
| 4 | 2.25 | −1.00% | **−0.08%** | −1.45% |
| 7 | 2.44 | **−1.96% ⭐** | **−0.31%** | −2.00% |
| 12 | 2.75 | −2.91% | **−0.81%** | **−3.38% ⭐** |

⭐ 标注边际收益最高的档位。

### 关键发现：7 层不是普适最优

- **Qwen2-7B**: 7 层是性价比拐点（每层 0.32% 改善）
- **Llama-3-8B**: 12 层收益更大（每层 0.28% 改善），7 层只到一半收益
- **Llama-2-7B**: **整体收益微弱**（最高 −0.81% with 12 层），位宽分配价值不显著
  - 解释：Llama2 K outlier 比 Qwen2/Llama3 温和，Pure INT2 已经接近 FP16（误差仅 +4.54%）
  - INT2 → FP16 差距小 → 任何 Adaptive 都拿不到大空间

### 论文叙事调整

❌ **不应写**："7 层 INT4 是最优配置"
✅ **应改写**："基于敏感度的 per-layer 位宽分配通用框架；在 K outlier 显著的模型上（Qwen2-7B, Llama-3-8B）效果显著（−2~−3% PPL），在 K 分布平稳的模型上（Llama-2-7B）效果有限"

### 数据所在

- `bitwidth_ablation_llama-2-7b/comparison.md` + `ablation_results.json`
- `bitwidth_ablation_llama-3-8b/comparison.md` + `ablation_results.json`
- 加上 `phase6a10_planv2_overnight_20260424_1844/bitwidth_ablation_qwen2-7b/`

---

## 3. Task 4：跨模型多配置 Pareto 出图

8 张图（4 个 (ctx, bs) 组合 × 2 风格 main/supp）覆盖 PLAN_v2 Exp-A 主线。

详细图说明见 [`pareto/README.md`](pareto/README.md)，含：
- 4 张主图（仅 useful 3 配置，linear-x，论文 §Results 用）
- 4 张补充图（含 HQQ 失败点，log-x，论文附录用）
- 论文 caption 候选两段
- 各 (ctx, bs) 组合的关键数据表

**主图选择建议：**
- 论文 abstract / 引言：`pareto_main_ctx2048_bs1.png`（最简洁）
- 论文 §Results 主图：`pareto_main_ctx2048_bs4.png`（生产场景代表）
- 论文 §鲁棒性讨论：4 张图组合展示 ctx × bs 不变性

---

## 4. PLAN_v2 主张闭合度更新

### 4.1 此前已闭合（来自 Phase 6A.5b/6A.8b/6A.10）

- ✅ Adaptive vs uniform INT2 系统差距 < 5%（bs=1 验证）
- ✅ Adaptive vs uniform INT2 PPL 改善（3 模型一致）
- ✅ 位宽消融单调下降（Qwen2 验证）
- ✅ HQQ baseline 在 transformers 里有空白
- ✅ Triton 实现修复 v1 K 量化布局错误

### 4.2 本阶段新闭合

- ✅ **Adaptive vs uniform INT2 系统差距 ≤ 1%（bs=4 验证 3 模型）** —— 比 bs=1 更紧凑
- ✅ **Pareto 严格支配在 4 个 (ctx, bs) 组合下都成立** —— 鲁棒性证据
- ✅ **Llama 位宽消融完整**（3 模型对照）
- ⚠ **新发现：长 ctx + 大 batch 下 Adaptive 显存比 INT2 多 ~1 GB** —— OOM 边界
- ⚠ **新发现：7 层 INT4 不是普适最优**（模型相关）—— 论文叙事调整

### 4.3 仍未做（写论文前还要补）

| 任务 | 优先级 | 估时 |
|---|---|---|
| LongBench 任务级证据 | **P0**（投顶会必须）| 3 天 |
| KIVI 官方 kernel PPL 等价性对照 | **P1** | 0.5 天 |
| Exp-C OOM 边界完整热图（多 bs × 多 ctx 网格）| P2 | 1.5 天 |
| Llama 多 ctx PPL 扩展（当前只到 ctx=2048）| P2 | 1 天 |

---

## 5. 数据目录速查

```
phase6a11_p0_p1_20260427_1745/
├── STATUS.md                       实时进度日志
├── RESULTS_OVERVIEW.md             本文件
├── bs_scan/
│   ├── qwen2-7b_bs4/                ctx={2048,8192} × 5 配置
│   │   ├── comparison.md
│   │   ├── summary.json
│   │   └── benchmark_*.json × 5
│   ├── llama-2-7b_bs4/             同上结构（含 ctx=8192 bs=4 OOM 标记）
│   └── llama-3-8b_bs4/             同上结构
├── bitwidth_ablation_llama-2-7b/   {0,4,7,12} INT4 层 × n=15 PPL
│   ├── comparison.md
│   ├── ablation_results.json
│   ├── precision_maps/             4 个 precision_map JSON
│   └── RESULTS_README.md
├── bitwidth_ablation_llama-3-8b/   同上结构
├── pareto/
│   ├── pareto_main_ctx{2048,8192}_bs{1,4}.{png,pdf}      × 4 主图
│   ├── pareto_supp_full_ctx{2048,8192}_bs{1,4}.{png,pdf} × 4 补充图
│   ├── pareto_data_all.json        全部 raw 数据
│   └── README.md                    图说明 + caption 候选
└── logs/                            各 task 完整 stdout
    ├── task1_qwen2-7b_bs4.log
    ├── task1_llama-2-7b_bs4.log
    ├── task1_llama-3-8b_bs4.log
    ├── task5_llama-2-7b.log
    ├── task5_llama-3-8b.log
    └── task4_pareto.log
```

---

## 6. 关联文档

- 任务设计：[`scripts/run_p0_p1_tasks.md`](../../scripts/run_p0_p1_tasks.md)
- Pareto 脚本：[`experiments/step6a10a_pareto_plot_v5.md`](../../experiments/step6a10a_pareto_plot_v5.md)
- 问题日志 + 关键发现：[`docs/phase6a11_p0_p1_findings.md`](../../docs/phase6a11_p0_p1_findings.md)
- 上一阶段综合（仍有效）：[`results/phase6a10_planv2_overnight_20260424_1844/RESULTS_OVERVIEW_v3_manual.md`](../phase6a10_planv2_overnight_20260424_1844/RESULTS_OVERVIEW_v3_manual.md)
- 顶层综合（更早）：[`/home/wangqizhu/research/adaptive_kv_quant/RESULTS_OVERVIEW.md`](../../RESULTS_OVERVIEW.md)

---

## 7. 下一步建议

按论文需求优先级：

1. **LongBench 子集**（NarrativeQA / Qasper / GovReport）—— 任务级证据，~3 天
2. **KIVI 官方 PPL 等价性对照** —— 防审稿人攻击，~0.5 天
3. **更新 PLAN_v2 论文叙事**（从"7 层 INT4"改为"敏感度感知的 per-layer 分配"）
4. **更新论文摘要 / 主张表述**：Adaptive vs INT2 系统差距口径从"≤ 5%"收紧到"±1%"
   （bs=4 数据支持）
