# `experiments/step6a17b_plot_corrected.py` 模块说明

## 作用

合并 Phase 6A.17 主 grid 数据 + 6A.17b cold-start 修正数据，生成**修正后的 OOM map 与 vs HQQ heatmap**。
对 Llama-2 ctx=8192 bs=4 的 5 个 cell 用 6A.17b 数据替换原 6A.17 中受 fragmentation 污染的 OOM 数据。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--main_dir` | `results/phase6a17_system_full_grid_20260428_1557` | 6A.17 主 grid 输出目录 |
| `--rerun_dir` | `results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014` | 6A.17b cold-start 输出目录 |

## 输出

`<rerun_dir>/`：

| 文件 | 用途 |
|---|---|
| `all_results_merged.json` | 合并后的全 grid 数据（备查）|
| `figures/fig_oom_map_corrected.{png,pdf}` | 修正后的 OOM map（Llama-2 ctx=8192 bs=4 上 INT4/INT2 由红变绿）|
| `figures/fig_speedup_corrected.{png,pdf}` | 修正后的 vs HQQ heatmap（最强单点 +86.8%）|

## 合并规则

```python
for cell in 6A.17b 修正:
    merged[model][config][bs][ctx] = 6A.17b 数据  # 覆盖原 6A.17 数据
其他 cell 保持 6A.17 原值
```

## 与之前 fig 区别

`step6a17_plot.py` 生成的图基于污染数据；本脚本生成的图是修正版。论文应**用本脚本输出的图替换**原 `phase6a17_*/figures/fig3_oom_map.png` 和 `fig2_speedup_vs_hqq.png` 中关于 Llama-2 ctx=8192 bs=4 的部分。

## 时间预算

< 10 sec（matplotlib 绘图，无 GPU 计算）

## 用法

```bash
python experiments/step6a17b_plot_corrected.py
```
