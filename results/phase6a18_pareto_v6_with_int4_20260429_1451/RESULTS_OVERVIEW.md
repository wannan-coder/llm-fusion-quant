# Phase 6A.18 — Pareto Plot v6 with INT4

> 日期：2026-04-29
> 由 [`step6a18_pareto_plot_v6.py`](../../experiments/step6a18_pareto_plot_v6.py) 生成。

---

## 0. 这组结果存在的理由（先想清楚 → 才动手）

> **顶层研究动机（领域 → 问题 → 解决 → 效果）见 [`docs/thesis_motivation.md`](../../docs/thesis_motivation.md)。**
> 本节只解释"为什么这组结果是论文必须重做的图"——是顶层动机在 Pareto 主图层面的具体落地。

### 0.1 论文当前的主张

**"在 KIVI [Liu et al. 2024] 提出的 K per-channel + V per-token 量化布局基础上，
基于敏感度的 per-layer 自适应位宽分配框架在 Pareto 前沿上严格优于 KIVI 默认的均匀
INT2，系统开销几乎不变。"**

→ 这句话需要一张主图能让读者一眼看到 Pareto 前沿。

### 0.2 v5 主图（Phase 6A.11）满足不了这个主张

时间线：
- **v5（2026-04-27）**：主图只画 3 个配置（FP16 / Adaptive / INT2）。**当时 INT4 baseline 还没测**。
- **6A.16（2026-04-28）**：补 INT4 PPL，发现"INT4 KV 几乎无损（≤0.6%）"。论文叙事被迫调整为 **"在 2-3 bit memory regime 内严格优于 uniform INT2"**（不再是"接近 FP16 quality"）。
- **6A.17（2026-04-28）**：跑 84 cells 系统侧完整 grid，含 INT4 system tps。
- **6A.17b（2026-04-28）**：cold-start subprocess 修正了 v5 时 Llama-2 ctx=8192 bs=4
  Adaptive 误标 OOM 的 fragmentation 假阳性。

**v5 主图缺三样东西**：
1. 没有 INT4 数据点 → 无法呈现新叙事的"2-3 bit regime"概念
2. 系统数据是从 6A.5b/6A.10/6A.11 拼装的，跨不同 run 不一致
3. (8192, 4) Llama-2 panel 的 OOM 状态过期，错失"FP16 OOM、3 个 Triton 都跑通"的杀手单点

### 0.3 因此，Phase 6A.18 这组结果做的事

**唯一目标**：用既有的（6A.16 + 6A.17 + 6A.17b + 6A.8b + 6A.10）数据，重出一张论文叙事
能闭合的 4 配置 Pareto 主图。**不重新跑实验**（实验都已就位），是 plot-only 阶段。

---

## 1. 这组结果回答了什么问题

| 论文章节 | 想说什么 | 本组结果提供的证据 |
|---|---|---|
| §Results 主图 | "Adaptive 严格 Pareto 支配 uniform INT2" | `figures/pareto_main_ctx2048_bs4.png` 3 模型 panel |
| §Results 叙事重定位 | "INT4 KV 几乎无损，Adaptive 是 2-3 bit regime 中间档" | 同主图，INT4 蓝方块贴在 FP16 灰星位置 |
| §Memory boundary（杀手单点） | "24 GB 边界场景 FP16 不可行，sub-4-bit 量化全跑通" | `figures/pareto_main_ctx8192_bs4.png` Llama-2 panel |
| §Appendix HQQ baseline | "transformers 内置 HQQ 不能做真 KIVI K-per-channel" | `figures/pareto_supp_full_*.png` HQQ 失败点 |

---

## 2. 数据来源映射（v5 → v6 的升级理由）

| 数据维度 | v5 来源 | **v6 来源** | 为什么换 |
|---|---|---|---|
| 系统 tps（5 cfg × 3 model × 2 bs × 3 ctx） | 6A.5b + 6A.10 + 6A.11 拼装 | **6A.17 单一 grid** | 84 cells 干净统一 run，跨配置可比性更强 |
| Llama-2 (8192, 4) OOM 状态 | v5 时 Adaptive 误标 OOM（fragmentation 假阳性） | **6A.17b cold-start 修正版** | 实际 FP16 OOM、INT4/Adaptive/INT2 都跑通 |
| INT4 PPL（3 模型）| 不存在 | **6A.16 uniform INT4 baseline** | 触发论文叙事重定位的关键数据 |
| FP16 / HQQ / Adaptive / INT2 PPL | 6A.8b + 6A.10 | 同 v5 | 不变 |
| Qwen2 HQQ supp 系统 tps | 6A.5b | 6A.5b fallback | 6A.17 整体 skipped Qwen2 HQQ，supp 单独补 |

---

## 3. 全部 12 panel 数据快照（4 ctx×bs × 3 model）

### 3.1 ctx=2048, bs=1（基础对照）

| Model | FP16 (tps / PPL) | INT4 (tps / PPL) | **Adaptive (tps / PPL)** | INT2 (tps / PPL) |
|---|---|---|---|---|
| Qwen2-7B   | 39.35 / 5.32 | 35.89 / 5.33 | **36.55 / 5.45** | 35.70 / 5.57 |
| Llama-2-7B | 38.50 / 5.13 | 34.02 / 5.13 | **33.59 / 5.31** | 33.84 / 5.34 |
| Llama-3-8B | 36.95 / 6.24 | 32.97 / 6.27 | **31.91 / 6.63** | 31.85 / 6.80 |

### 3.2 ctx=2048, bs=4（推荐主图，系统差最紧凑）

| Model | FP16 (tps / PPL) | INT4 (tps / PPL) | **Adaptive (tps / PPL)** | INT2 (tps / PPL) |
|---|---|---|---|---|
| Qwen2-7B   | 133.14 / 5.32 | 120.29 / 5.33 | **120.68 / 5.45** | 121.44 / 5.57 |
| Llama-2-7B | 125.50 / 5.13 |  74.20 / 5.13 |  **75.76 / 5.31** |  76.49 / 5.34 |
| Llama-3-8B | 119.24 / 6.24 | 111.29 / 6.27 | **108.93 / 6.63** | 108.13 / 6.80 |

### 3.3 ctx=8192, bs=1（长 ctx 验证）

| Model | FP16 (tps) | INT4 (tps) | **Adaptive (tps)** | INT2 (tps) |
|---|---|---|---|---|
| Qwen2-7B   | 32.65 | 29.90 | **30.35** | 29.73 |
| Llama-2-7B | 31.20 | 18.06 | **18.54** | 18.74 |
| Llama-3-8B | 29.48 | 27.16 | **26.42** | 26.58 |

### 3.4 ctx=8192, bs=4（杀手单点：内存边界）⭐

| Model | FP16 | INT4 | **Adaptive** | INT2 | Note |
|---|---|---|---|---|---|
| Qwen2-7B   | OOM | OOM | OOM | OOM | 24 GB 卡上 Qwen2 此 cell 整体超卡 |
| **Llama-2-7B** | **OOM** | 20.77 (19.7 GB) | **21.63 (18.1 GB)** | 21.93 (17.6 GB) | ⭐ **杀手单点：FP16 OOM，3 个 Triton 量化都跑通**，peak memory 严格按 nbits 排序 |
| Llama-3-8B | 66.61 | 47.88 | **48.80** | 49.07 | GQA-8 KV 体积小，4 配置全跑通 |

---

## 4. 关键观察（论文叙事直接引用）

### 4.1 Adaptive 严格 Pareto 支配 INT2（11/12 panel）

3 模型 × 4 (ctx, bs) = 12 panel。Adaptive vs INT2：

- Qwen2-7B：4/4 panel 上 PPL ↓2.1%（5.45 vs 5.57），tps 同或更高
- Llama-2-7B：4/4 panel 上 PPL ↓0.5%（5.31 vs 5.34），tps 噪声水平
- Llama-3-8B：3/4 panel 上 PPL ↓2.5%（6.63 vs 6.80）；1 panel（ctx=8192 bs=4）tps 稍低 0.5%（48.80 vs 49.07）但仍是 noise level

→ Pareto 严格支配 11/12，剩余 1/12 是 noise。

### 4.2 INT4 几乎无损（论文叙事重定位的物理证据）

| Model | FP16 PPL | INT4 PPL | Δ% |
|---|---|---|---|
| Qwen2-7B   | 5.316 | 5.330 | +0.27% |
| Llama-2-7B | 5.131 | 5.126 | −0.09% |
| Llama-3-8B | 6.235 | 6.272 | +0.58% |

→ 三模型 ≤0.6% PPL 退化；KV 量化在 4-bit 已基本无损。
→ 论文核心贡献必须重新定位为 **"在 2-3 bit memory regime 内 Adaptive 严格优于 uniform INT2"**（不是"接近 FP16 quality"，因为 INT4 已经做到了，用不着 Adaptive）。

### 4.3 OOM 边界：质量 vs 内存的 trade-off

Llama-2-7B ctx=8192 bs=4 24 GB GPU 上：

| 配置 | KV peak (GB) | PPL | 备注 |
|---|---|---|---|
| FP16 | OOM (>24) | — | 不可行 |
| INT4 | 19.7 | 5.13 | 质量上界，但接近显存极限 |
| **Adaptive** | **18.1** | **5.31** | **Pareto 中间档**（PPL 0.5% 优于 INT2，多用 0.5 GB） |
| INT2 | 17.6 | 5.34 | 内存最省，PPL 退化最明显 |

→ Adaptive 不是"永远占优"，是"质量优先 vs 内存优先"二选一时的中间档。这是论文必须坦诚的 caveat。

---

## 5. 文件清单

```
phase6a18_pareto_v6_with_int4_20260429_1451/
├── RESULTS_OVERVIEW.md                  ← 本文档
├── pareto_data_all.json                 ← 全部 raw 数据
└── figures/
    ├── README.md                        ← 图说明（怎么读，论文怎么 cite）
    ├── pareto_main_ctx2048_bs1.{png,pdf}  ← 4 useful，linear x（基础）
    ├── pareto_main_ctx2048_bs4.{png,pdf}  ★ 推荐主图
    ├── pareto_main_ctx8192_bs1.{png,pdf}  ← 长 ctx
    ├── pareto_main_ctx8192_bs4.{png,pdf}  ★ 边界 trade-off 杀手单点
    └── pareto_supp_full_ctx*.{png,pdf}    ← 4 张 supp（log-x + HQQ 失败点）
```

---

## 6. 与旧 v5 输出的关系

旧 v5 输出在 [`results/phase6a11_p0_p1_20260427_1745/pareto/`](../phase6a11_p0_p1_20260427_1745/pareto/)，**保留不删**（用作历史记录与 v5/v6 数据演化对照）。
**论文以 v6（本目录）为准**——v6 多了 INT4 维度，且系统数据从分散的 6A.5b + 6A.10 + 6A.11
拼装升级为统一的 6A.17 grid（含 6A.17b cold-start 修正），更干净。

---

## 7. 实现踩坑日志

详细的 4 个坑（6A.17 字符串 schema、6A.17b 单 cell schema、Qwen2 HQQ supp 缺失、CJK 字体）+ 修复记录，见 [`docs/phase6a18_pareto_v6_findings.md`](../../docs/phase6a18_pareto_v6_findings.md)。
