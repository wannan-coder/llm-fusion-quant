# `experiments/jetson/step6b3_energy_analyzer.py` 模块说明

## 作用

**Phase 6B Stage 3：能效分析（无新实验）**。从 Stage 1 + 2 已有的 `all_results.json` 中提取 power / energy_per_token 字段，生成论文 §4.6.3 Edge Energy Efficiency 章节的能效表 + 3 张柱状图 / 散点图。

**关键**：本脚本**不跑 GPU**，纯分析。可在 Jetson 上跑也可拷数据回云端跑。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--grid_dir` | None | Phase 6B.1 输出目录（含 all_results.json）|
| `--longctx_dir` | None | Phase 6B.2 输出目录 |
| `--out_dir` | （None auto）| |

至少要给 `--grid_dir` 或 `--longctx_dir` 之一（两个都给最好）。

## 输出

`results/phase6b3_energy_analysis_<YYYYMMDD_HHMM>/`：

```
phase6b3_energy_analysis_<ts>/
├── energy_table.md             完整能效表 + per-cell ranking
└── figures/
    ├── README.md               图说明
    ├── fig_energy_per_token.{png,pdf}
    ├── fig_tokens_per_joule.{png,pdf}
    └── fig_power_vs_tps.{png,pdf}
```

## 输出指标解释

| 指标 | 公式 | 越好越... |
|---|---|---|
| `energy_per_token_mJ` | total_energy_J / total_tokens × 1000 | 越低越好 |
| `tokens_per_joule` | 1000 / energy_per_token_mJ | 越高越好 |
| `power_W` | mean GPU+CPU+DRAM power | 与 tps 一起看 |

## 何时使用

- ✅ Stage 1 + 2 跑完后做能效分析（按 [`docs/phase6b_design.md`](../../docs/phase6b_design.md) Day 4）
- ✅ 云上跑（不依赖 Jetson）
- ❌ 数据没采到（mock 模式 / Stage 1+2 没跑）时 —— 数据无意义

## 用法

```bash
# 基础用法（同时分析 Stage 1 + 2）
python experiments/jetson/step6b3_energy_analyzer.py \
    --grid_dir results/phase6b1_jetson_grid_<ts>/ \
    --longctx_dir results/phase6b2_long_ctx_push_<ts>/

# 只分析 Stage 1
python experiments/jetson/step6b3_energy_analyzer.py \
    --grid_dir results/phase6b1_jetson_grid_<ts>/
```

## 时间预算

< 30 sec（matplotlib 绘图）。

## 与其他模块依赖

- 读取 `experiments/jetson/step6b1_jetson_grid.py` 的输出
- 读取 `experiments/jetson/step6b2_long_ctx_push.py` 的输出
- 不跑 GPU，不需要 PyTorch

## 论文 §4.6.3 用法

```text
"Figure X shows tokens-per-joule across 5 KV configurations on Jetson AGX Orin
64GB. Compared to FP16 KV at ctx=8192 bs=1, our Triton Adaptive 2.5-bit
configuration achieves +X% energy efficiency (Y tokens/J vs Z tokens/J).
The improvement scales with context length: at ctx=32K, Adaptive achieves
+W% efficiency over FP16, demonstrating that low-bit KV quantization is
essential for power-efficient long-context edge inference."
```

## 注意事项

1. 如果 Stage 1 / 2 的 `power_mode` 是 `mock`（云上 smoke 数据），本脚本仍会生成图，但**数字无意义**。要看 figures/README.md 提示来决定是否真实
2. 如果某 cell 没采到 power（旧数据），`energy_per_token_mJ=0`，会被自动过滤
3. Cell 必须 `status=ok`，OOM/error/skipped 自动过滤

## 测试方法

### 云上 smoke

```bash
# 用 Stage 1 smoke 输出（mock power）跑一下
python experiments/jetson/step6b3_energy_analyzer.py \
    --grid_dir results/phase6b1_jetson_grid_<smoke_ts>/
```

期望：1 个有效 cell，生成 1 个 bar、3 张图（数字都是 mock，但格式正确）。

### Jetson 数据上跑

```bash
# Stage 1+2 跑完后
python experiments/jetson/step6b3_energy_analyzer.py \
    --grid_dir results/phase6b1_jetson_grid_<jetson_ts>/ \
    --longctx_dir results/phase6b2_long_ctx_push_<jetson_ts>/
```

期望：图中 power_W 在 15-50W 区间，能效 ranking 显示 INT2 > Adaptive > INT4 > FP16。
