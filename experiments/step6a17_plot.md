# `experiments/step6a17_plot.py` 模块说明

## 作用

读取 Phase 6A.17 数据，生成论文 §System Performance 章节用的 3 张图。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--results_dir` | （必填）| Phase 6A.17 输出目录（含 `all_results.json`）|
| `--ctx` | 2048,4096,8192 | 上下文长度 grid |
| `--bs` | 1,4 | batch size grid |
| `--models` | qwen2-7b,llama-2-7b,llama-3-8b | 要画的模型 |

## 输出

`<results_dir>/figures/`：

| 文件 | 用途 |
|---|---|
| `fig1_tps_vs_ctx_3models.{png,pdf}` | 主图：3 行（模型）× 2 列（bs）panel，每 panel 5 配置 tps vs ctx 折线 |
| `fig2_speedup_vs_hqq.{png,pdf}` | heatmap：(ctx, bs) × Triton config，cell=tps Δ% vs HQQ。仅 Llama-2/3 |
| `fig3_oom_map.{png,pdf}` | OOM map：5 配置 × 6 (ctx,bs) × 3 模型，绿色=OK、红色=OOM、灰色=SKIP，OK cell 标 tps 数值 |

## 设计决策

- **Adaptive 用粗绿线 + 钻石标记**（强调论文方法）
- **HQQ 用红色虚线**（baseline 对照）
- **PNG @ 200 dpi + PDF 矢量**（论文用 PDF，预览用 PNG）
- 不画 SKIP cell 的折线段（避免误导）
- fig2 heatmap 用 RdYlGn colormap，0% 居中，∈[-10%, +100%]

## 时间预算

< 30 sec（matplotlib 绘图，无 GPU 计算）

## 与其他模块依赖

- `results/phase6a17_system_full_grid_<ts>/all_results.json`
- `matplotlib`（venv 已装）

## 用法示例

```bash
cd /home/wangqizhu/research/adaptive_kv_quant
python experiments/step6a17_plot.py --results_dir results/phase6a17_system_full_grid_20260428_1557/
```
