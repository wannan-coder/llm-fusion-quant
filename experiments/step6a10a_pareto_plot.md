# `experiments/step6a10a_pareto_plot.py` 模块说明

## 作用

PLAN_v2 主线证据可视化：从 6A.5b（系统 tps）+ 6A.8b（PPL）现成数据生成 Pareto 散点图。
不需要 GPU。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--system_dir` | 自动找最新的 `phase6a5b_singlecard_v2_kivihqq_qwen2-7b_*` | 系统数据目录 |
| `--ppl_dir` | 自动找最新的 `phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_*` | PPL 数据目录 |
| `--out_dir` | （必填）| 输出目录 |
| `--ctx` | 2048 | 选择哪个 ctx 画 Pareto |

## 输出

`<out_dir>/`：
- `pareto_data.json` — 5 配置的 (label, tps, ppl, peak_mb)
- `pareto_ctx<N>_bs1.png` — 散点图（matplotlib）

## 图表元素

- X 轴：Autoregressive PPL（越低越好），HQQ 极端值截断到 100 + 标注 "(broken)"
- Y 轴：Decode tokens/s（越高越好）
- 5 个点：FP16 KV / HQQ axis=0 / HQQ axis=1 / Fused INT2 v2 / Fused Adaptive v2
- 不同颜色 + 不同 marker
- Adaptive 用更大的 marker 突出
- 自动标注 Adaptive vs INT2 的 Δtps 与 ΔPPL

## Pareto 主张直观判定

如果图上 Adaptive 点 **位于 INT2 点的左上方**（更低 PPL + 不低于 INT2 的 tps），
即视觉化的 "严格支配"。
