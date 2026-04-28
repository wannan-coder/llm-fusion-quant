# Phase 6A.10c 结果说明：Adaptive 位宽消融 (Llama-2-7B)

## 作用

PLAN_v2 Exp-G：扫描 INT4 层数 { 0, 4, 7, 12 }，
按 Phase 5A 的敏感度排序选 top-N 层用 INT4，其余 INT2。验证：
1. PPL 是否随 INT4 层数单调下降（应该是）
2. 是否存在饱和点（平均 bit 增加但 PPL 改善变小）
3. 论文中"7 层 INT4"是否是性价比最佳选择

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | 主结果表 + 趋势解读 |
| `ablation_results.json` | 全数值（含 per_sample_ppls）|
| `precision_maps/precision_map_int4_<N>layers.json` | 4 种 precision_map 各自 |
| `RESULTS_README.md` | 本文件 |
