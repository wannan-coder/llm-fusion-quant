# `experiments/step6a10a_pareto_plot_v5.py` 模块说明

## 作用

跨 (ctx, bs) × 3 模型的 Pareto 散点图集合。v4 仅 ctx=2048 bs=1 单点，v5 扩展到
4 个 (ctx, bs) 组合：(2048,1), (2048,4), (8192,1), (8192,4)。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--overnight_dir` | （必填）| `results/phase6a10_planv2_overnight_*`（含 bs=1 数据 + Llama 模型 ppl）|
| `--bs_scan_dir` | （必填）| `results/phase6a11_p0_p1_*/bs_scan`（Task 1 输出，含 bs>1 系统数据）|
| `--out_dir` | （必填）| 输出目录 |

## 数据来源映射

| 配置 | tps 数据来源 | PPL 数据来源 |
|---|---|---|
| Qwen2 bs=1 | `phase6a5b_*qwen2-7b_20260424_1802` | `phase6a8b_*qwen2-7b_20260424_1755` |
| Llama bs=1 | `phase6a10_overnight/<model>/system/` | `phase6a10_overnight/<model>/ppl/` |
| 任意 bs>1 | `phase6a11_p0_p1_*/bs_scan/<slug>_bs<N>/` | 同 bs=1 来源（PPL 与 batch 无关）|

## 输出

`<out_dir>/`：
- `pareto_main_ctx<C>_bs<B>.{png,pdf}` × 4 — zoomed 主图（仅 useful 3 配置），4 个 (ctx, bs) 组合
- `pareto_supp_full_ctx<C>_bs<B>.{png,pdf}` × 4 — log-x 全图（含 HQQ 失败点）
- `pareto_data_all.json` — 全部 raw 数据（4 (ctx,bs) × 3 model × 5 config）

## 排版

继承 v4 的"hollow INT2 圆 + filled Adaptive Diamond"设计，避免 marker 遮盖。
3-panel 横排（每模型一个），fig title 显示 (ctx, bs) 组合。

## PPL × bs 的注意

PPL 与 batch 无关（per-token NLL 不依赖 batch），所以所有 bs 的 panel 复用
prefix=1024 时的 PPL 值。论文 caption 必须明确这点。
