# `experiments/step6a10a_pareto_plot_v3.py` 模块说明

## 作用

学位论文级 Pareto 散点图（修正 v1 截断 / v2 标记覆盖 / 数据 mix-up 三个问题）。
读取 6A.5b（系统 tps）+ 6A.8b（autoregressive PPL）数据，每个模型一个 panel，
强调 Adaptive 在 (PPL, tps) 平面上严格支配 uniform INT2。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--overnight_dir` | （必填）| `results/phase6a10_planv2_overnight_*` |
| `--out_dir` | （必填）| 输出目录 |
| `--ctx` | 2048 | Pareto 散点图选取的 ctx（系统侧 ctx 取值，PPL 用 prefix=1024 + eval=128） |

## 输出

`<out_dir>/`：
- `pareto_main_zoom.{png,pdf}` — **论文 §Results 主图**：linear-x，仅 FP16/INT2/Adaptive 三点，
  zoomed 到 useful 范围；展示 Pareto 严格支配
- `pareto_supp_full.{png,pdf}` — **论文 §附录 / Discussion**：log-x，含全 5 配置（包括
  HQQ axis=0/1 失败点），完整 transformers 生态对照
- `pareto_data_3models.json` — 用于绘图的 raw 数据（5 配置 × 3 模型）

## 排版规范

- 字体：`DejaVu Serif`（fallback Times / Liberation Serif），axis label 12pt / tick 10pt /
  legend 10pt
- 配色：Wong 2011 colorblind-safe 7-color 子集
- 标记：FP16=star，HQQ=X/P，INT2=circle，Adaptive=diamond（略大 + 黑边强调，但不至于覆盖 INT2）
- DPI：300（PNG），矢量字体嵌入（PDF）
- 子图标 (a) (b) (c)
- Pareto 前沿用虚线连接（FP16 → Adaptive → INT2）
- main_zoom 中加 INT2 → Adaptive 改善方向箭头

## v1 → v2 → v3 修订记录

| 版本 | 主要问题 | 修复 |
|---|---|---|
| v1 (`step6a10a_pareto_plot.py`) | 截断 PPL > 100 标 "(broken)"，丢失定量信息；单图含 5 点导致拥挤 | — |
| v2 (`step6a10a_pareto_plot_v2.py`) | 数据 mix-up（Qwen2 fallback glob 抓到 Llama 数据）；Adaptive Diamond 覆盖 INT2 Circle | 部分修复 |
| **v3（本文件）** | 修复数据加载（Qwen2 hardcode 正确路径）+ 标记尺寸更平衡 + 加改善方向箭头 + (a)(b)(c) 子图标签 | ✅ |

## 与其他模块依赖

- `results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_20260424_1802/summary.json` — Qwen2 系统数据
- `results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_20260424_1755/ppl_results.json` — Qwen2 PPL
- `<overnight_dir>/llama-2-7b/{system,ppl}/` — Llama2 数据
- `<overnight_dir>/llama-3-8b/{system,ppl}/` — Llama3 数据
