# 结果目录说明：Phase 6A.8b 自回归 PPL（5 配置 + 双 HQQ baseline）

> 这是 PLAN_v2 主线证据的"质量侧"，**用同一份 v2 实现 + 两种 HQQ axis 配置**重测，
> 替代 6A.8（缺 HQQ axis=1）。配合 6A.5b 的系统数据构成 Pareto 严格证据。

## 一句话结论

| 比较 | 结果 |
|---|---|
| **Fused INT2 v2 vs FP16 KV** | +4.7% PPL（5.57 vs 5.32，接近 FP16）|
| **Fused Adaptive v2 vs Fused INT2 v2** | **−2.1% PPL**（5.45 vs 5.57，闭合 48% FP16↔INT2 差距）|
| HQQ axis=0 / axis=1 vs FP16 | +38900% / +956800% （两种 HQQ 都崩，差不可用）|

→ HQQ 在 transformers 里没有 KIVI canonical 配置，**v2 fused 是 Qwen2-7B 上唯一可用的 INT2 KV 量化路径**。

## 5 个配置完整数据

| 配置 | PPL | mean NLL | vs FP16 (Δ%) | vs HQQ axis=1 (Δ%) | vs Fused INT2 v2 (Δ%) |
|---|---|---|---|---|---|
| AWQ + FP16 KV | **5.32** | 1.671 | baseline | -100.0% | -4.5% |
| AWQ + HQQ KV2 axis=0 | 2076.32 | 7.638 | +38917% | -95.9% | +37196% |
| AWQ + HQQ KV2 axis=1 | **50883.36** | 10.837 | +956731% | baseline | +913995% |
| AWQ + Fused INT2 v2 | **5.567** | 1.717 | +4.7% | -100.0% | baseline |
| AWQ + Fused Adaptive v2 | **5.450** | 1.696 | +2.5% | -100.0% | **-2.1%** |

n_samples = 20, prefix_len = 1024, eval_len = 128, n_tokens = 2560/config

## 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | **主结果**：5 配置 PPL 对比表 + Adaptive vs Fused INT2 v2 自动判定 |
| `ppl_results.json` | 全部数值（PPL/NLL/per-sample PPL/耗时）|
| `RESULTS_README.md` | 本文件 |

## 关键发现：HQQ 在 transformers 里都不是 KIVI

| HQQ 配置 | 实际行为 | 是 KIVI K-per-channel? |
|---|---|---|
| `axis_key=0` | 跨 token 稀疏采样分组（步长 = numel/group_size）| ✗ |
| `axis_key=1` | 沿 head_dim 连续分组（V-style）| ✗ K 走 V-style 是错的 |
| `axis_key=-2` | **不支持**（transformers raise ValueError）| ✗ 想用都不行 |

→ 我们自研的 v2 fused kernel 的不可替代性得到证实。详见
[`docs/phase6a9_pre_planv2_fixes.md`](../../docs/phase6a9_pre_planv2_fixes.md)。

## "闭合 48% FP16-INT2 差距" 算式

```
FP16 PPL          = 5.32
Fused INT2 v2 PPL = 5.57   → INT2 引入的损失 = 5.57 - 5.32 = 0.25
Fused Adaptive PPL= 5.45   → Adaptive 残留损失 = 5.45 - 5.32 = 0.13
Adaptive 找回的损失 = 0.25 - 0.13 = 0.12
找回比例 = 0.12 / 0.25 = 48%
```

代价：平均位宽 2.0 → 2.5 bit（+25% KV 存储），系统开销几乎不变（+1~2.4% per 6A.5b）。

## 与其他实验的关系

| 实验 | 数据 | 关系 |
|---|---|---|
| 6A.7（v2 oracle PPL）| 4 配置 oracle PPL | 弃用，oracle 协议有偏差 |
| 6A.8（v2 自回归 PPL，旧 HQQ）| 4 配置 PPL | 被本目录替代 |
| **6A.8b（本目录）** | 5 配置 PPL | Pareto 纵轴 |
| **6A.5b（系统）** | 5 配置 tps/mem | Pareto 横轴 |
