# 结果目录说明：Phase 6A.5b 单卡 v2 系统对照（含双 HQQ baseline）

> 这是 PLAN_v2 主线证据的"系统侧"，**用 v2 fused kernel 重跑替代 6A.5（v1 数据）**。
> 配合 6A.8b 的 PPL 数据，5 个配置的 (tps, PPL) 都基于同一 v2 实现，可直接画 Pareto。

## 一句话结论

| 比较 | 结果 |
|---|---|
| **Fused INT2 v2 vs HQQ baseline tps** | +17~19%（4 个 ctx 一致）|
| **Adaptive vs Fused INT2 v2 tps** | ±2.4% 系统差几乎重合 |
| **Adaptive vs Fused INT2 v2 peak mem** | +0.1~1 MB（基本相等）|

→ 与 6A.5 (v1) 系统数据 +15~18% 一致，确认 **v2 修复语义但保持速度**。
配合 6A.8b PPL 数据，构成 Pareto 严格改进证据。

## 5 个配置完整数据（ctx=8192, bs=1）

| 配置 | tps (mean ± std) | ms/tok | peak MB |
|---|---|---|---|
| AWQ + FP16 KV | 34.89 ± 0.11 | 28.66 | 6937.7 |
| AWQ + HQQ KV2 axis=0 | 26.29 ± 0.25 | 38.04 | 6550.7 |
| AWQ + HQQ KV2 axis=1 | 26.61 ± 0.33 | 37.58 | 6550.7 |
| AWQ + Fused INT2 v2 | 31.14 ± 0.55 | 32.12 | 6774.7 |
| AWQ + Fused Adaptive v2 | 30.89 ± 0.95 | 32.40 | 6788.7 |

完整 4 个 ctx × 5 配置见 `comparison.md`。

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | **主结果**：5 配置 × 4 ctx 系统指标 + 主线/副线对照表 |
| `summary.json` | 5 个 benchmark JSON 的聚合 |
| `benchmark_<config>.json` | 每个配置独立结果（mean/std/p50/p95 tps、ms/tok、peak mem）|
| `sample_generations.json` | 各配置首轮生成的 token id（dump 用于事后核对）|
| `RESULTS_README.md` | 本文件 |

## 与其他实验的关系

| 实验 | 数据 | 关系 |
|---|---|---|
| 6A.5（v1 系统）| 旧的 v1 fused tps/mem | **被本目录替代** |
| **6A.5b（本目录）**  | v2 fused tps/mem，5 配置 | Pareto 横轴 |
| 6A.8（v2 PPL，旧 HQQ）| 4 配置 PPL | 被 6A.8b 替代 |
| **6A.8b（v2 PPL，双 HQQ）** | 5 配置 PPL | Pareto 纵轴 |

本目录与 6A.8b 配置 1:1 对应（5 个 key 完全相同），可直接配对画 Pareto 散点。

## 重要旁证：HQQ 两种 axis 都不是 KIVI

- HQQ axis=0：peak mem 5438 MB（ctx=512）
- HQQ axis=1：peak mem 5438 MB（同）
- 两者 tps 和 mem 几乎相同，但 PPL 一个 2074 一个 50883（见 6A.8b）—— 系统侧体现不出
  量化质量问题，必须看 PPL 才知道两个 HQQ 配置都不能用

## 注意

- Fused 比 HQQ 多用 ~12-238 MB 显存，原因：v2 K 残差 (≤63 tokens) + Triton scratch buffer。
  在 ctx=8192 时 Fused 6789 MB vs HQQ 6551 MB = +238 MB（约 +3.6%）。论文需说明这是
  正确实现 K-per-channel 的代价。
