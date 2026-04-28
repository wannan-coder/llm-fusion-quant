# `experiments/step6a14b_niah_plot.py` 模块说明

## 作用

从 `phase6a14_niah_*/all_results.json` 读 NIAH accuracy_grid，生成学位论文级热图。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--niah_dir` | （必填）| `results/phase6a14_niah_<ts>` 目录 |
| `--out_dir` | `<niah_dir>/heatmaps` | 输出目录 |

## 输出

`<out_dir>/`：

| 文件 | 内容 |
|---|---|
| `niah_grid_3models.{png,pdf}` | **9-panel 主图**：3 模型 × 3 配置网格，论文 §Results 用 |
| `niah_per_model_<slug>.{png,pdf}` × 3 | 每模型单独 1×3 图（紧凑版）|

## 图的设计语言

每 panel：
- X 轴：context length（如 1024, 2048, 4096, 8192）
- Y 轴：needle depth（10%, 25%, 50%, 75%, 90%）
- 颜色：accuracy（红=0 → 黄=0.5 → 绿=1）
- 格子内标数字：accuracy（黑/白字根据底色）

主图 9-panel：
- 行 = 模型（Qwen2-7B / Llama-2-7B / Llama-3-8B）
- 列 = 配置（FP16 KV / Fused INT2 v2 / Fused Adaptive v2）
- 共享 colorbar
- 行标签字体加粗

## 学位论文级排版

- 字体：DejaVu Serif（自动 fallback Times）
- DPI：300（PNG），矢量字体嵌入（PDF）
- 配色：`RdYlGn`（红黄绿，标准 NIAH 论文配色）
- 字号：11pt 标题 / 9pt tick / 8pt 格内数字

## 怎么读图

每行（同一模型）3 个 panel：
1. **FP16 KV**（左）：质量上界，accuracy 应接近 1.0
2. **Fused INT2 v2**（中）：均匀 INT2 baseline，accuracy 可能在长 ctx 深 depth 处略降
3. **Fused Adaptive v2**（右）：本文方法，accuracy 应不低于中间 panel

**关键比较**：右 panel vs 中 panel，绿色区域是否相同或更大？
- 如果 Adaptive 在长 ctx 深 depth 仍保持绿色，而 INT2 已经掉到黄/红 → **论文核心证据**：
  Adaptive 用 INT4 救敏感层确实保持了长距离检索能力

## 与其他模块依赖

- 上游：`step6a14_niah.py` 输出的 `all_results.json`
- 库：matplotlib, numpy
