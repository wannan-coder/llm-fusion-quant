# `experiments/step6a14_niah_plot.py` 模块说明

## 作用

读取 NIAH 数据生成学位论文级热图。支持 3 种视图：
1. **3 行 × 3 列大图**（论文主图候选）：每行模型，每列配置
2. **差值热图**（论文副图）：Adaptive − INT2 cell-wise Δaccuracy
3. **每模型独立 3-panel**（论文附录用）

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--niah_dir` | （必填）| `results/phase6a14_niah_*` 路径 |
| `--out_dir` | `<niah_dir>/heatmaps` | 覆盖输出目录 |

读取 `<niah_dir>/all_results.json` 中 `accuracy_grid` 嵌套字典。

## 输出

`<niah_dir>/heatmaps/`：

| 文件 | 用途 |
|---|---|
| `heatmap_grid_3models.{png,pdf}` | 主图：3 模型 × 3 配置 = 9 panel；x=ctx, y=depth, color=accuracy |
| `heatmap_diff_adaptive_vs_int2.{png,pdf}` | 差值图：3 模型 panel；color=ΔAdaptive vs INT2 |
| `heatmap_per_model_<slug>.{png,pdf}` × 3 | 每模型独立 3-panel |

## 排版

继承 v4/v5 Pareto 的 thesis 标准：
- DejaVu Serif，11–12.5pt，300 DPI，PDF 矢量
- 主热图：`RdYlGn` 颜色映射（红=低/绿=高），cell 内标数值
- 差值图：`RdBu_r` 颜色映射（蓝=Adaptive 弱/红=Adaptive 强）

## 阅读指引

### 主图（heatmap_grid_3models）

每个 panel 的 (x, y) 单元格颜色：
- 绿色越深 = accuracy 越高（≥0.8）
- 红色越深 = accuracy 越低（≤0.2）
- 看 panel **从左到右**（FP16 → INT2 → Adaptive）：
  - 应该看到 Adaptive panel 的颜色介于 FP16 和 INT2 之间或更接近 FP16
  - **危险信号**：Adaptive 比 INT2 红色更深（accuracy 更低）
- 看 panel **从上到下**（不同模型）：
  - 验证趋势在 3 个模型上一致

### 差值图（heatmap_diff_adaptive_vs_int2）

Δaccuracy 颜色：
- **红色 = Adaptive 比 INT2 好**（论文期望）
- 蓝色 = Adaptive 比 INT2 差（危险信号）
- 大多数 cell 红色 → 论文主张成立
- 散布红蓝 → 噪声大，需要更多 needle 验证

## 与其他模块依赖

- `matplotlib`（已安装）
- 不需要 GPU
- 输入数据来自 `experiments/step6a14_niah.py` 的 `all_results.json`
