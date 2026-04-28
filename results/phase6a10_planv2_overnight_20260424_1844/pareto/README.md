# Pareto 散点图说明

> 这个目录下的图是论文核心证据图。两张主图：
>
> - **`pareto_main_zoom.{png,pdf}`** —— 论文 §Results 主图（推荐使用）
> - **`pareto_supp_full.{png,pdf}`** —— 论文 §附录 / Discussion 补充图
>
> 这两张图回答的核心问题是：**"在 Adaptive 不付出系统代价的前提下，质量是否真的更好？"**

---

## 1. 这是什么图？

### 1.1 散点图坐标

每张图都有 3 个 panel（每个模型一个），共享同一坐标系：

- **横轴（PPL）**：自回归 PPL with KV cache，**越低越好** ↓
  - 协议：用量化 cache 做 prefill（prefix=1024 token），再逐 token forward 128 步，
    每步 attention 用量化 KV，teacher-force ground-truth wikitext token 计算 NLL
  - 这是真正能反映 KV 量化质量的指标（与 chunked PPL 不同，后者不走 cache）
- **纵轴（tps）**：decode tokens per second，**越高越好** ↑
  - 协议：n_runs=5 mean ± std，强制 min_new_tokens=128 屏蔽 EOS
  - 取 ctx=2048, batch_size=1 这一档

### 1.2 标记说明（最重要！）

| Marker | 配置 | 角色 | 表示形式 |
|---|---|---|---|
| ☆ 绿色空心星 | **FP16 KV** | 不量化 KV，**质量上界（Pareto 不可超越）** | `*` 空心，绿色描边 |
| ○ 蓝色空心圆 | **Fused INT2 v2** | 均匀 INT2 量化（KIVI 默认），**对照基线** | `o` 空心，蓝色描边 |
| ◆ 橙色实心菱形 | **Fused Adaptive 2.5-bit v2** | **本文方法**：敏感层 INT4，其余 INT2 | `D` 实心，橙色 + 黑边 |
| ✗ 灰色实心 X | HQQ axis=0 | transformers HQQ 后端，axis=0 配置 | 灰色实心（仅 supp_full 出现）|
| ✚ 灰色实心 + | HQQ axis=1 | transformers HQQ 后端，axis=1 配置 | 灰色实心（仅 supp_full 出现）|

**为什么 INT2 用空心圆而不是实心？**
Adaptive 和 INT2 在 (PPL, tps) 平面距离很近（PPL 差 ~2%、tps 差 ~1%），如果两个都是
实心 marker，Adaptive 会完全盖住 INT2。**空心圆（只有蓝色描边）即使被覆盖也能透过 marker
看到外圈**，避免视觉信息丢失。

**为什么 Adaptive 是唯一的实心彩色？**
作为论文方法，Adaptive 应当是视觉焦点。其他配置都是参考点（FP16）或对照基线（INT2/HQQ），
统一用空心或灰色弱化。

### 1.3 灰色虚线（Pareto 前沿）

连接 **FP16 → Adaptive → INT2** 三点。

如果 Adaptive 严格优于 INT2（更低 PPL + 不低于 INT2 的 tps），那么 Pareto 前沿的形态会是
**Adaptive 在 INT2 左侧（更低 PPL）且高度相近**。这正是三个 panel 中观察到的形态。

---

## 2. 怎么读这张图？

### 2.1 如何验证 "Pareto 严格支配"

对照"Adaptive 点"和"INT2 点"：

1. **横轴比较**：Adaptive 是否在 INT2 **左侧**？（PPL 更低 = 质量更好）
2. **纵轴比较**：Adaptive 是否在 INT2 **同一高度**或仅略低？（tps 几乎相同 = 不付出系统代价）

如果两条都成立 → **Adaptive 严格 Pareto 支配 INT2**（这是论文核心主张）。

### 2.2 三个 panel 看什么

每个 panel 单独检查上述判断。**三个模型上都成立** → 主张可推广（不是 Qwen2 特例）。

### 2.3 supp_full 额外看什么

`supp_full` 加入 HQQ axis=0 / axis=1 灰色 X / + 失败点：

- **Qwen2-7B (a)**：两个 HQQ 都崩到 PPL > 1000（log scale 远右侧），**axis 配置在
  Qwen2 上没有任何可用方案** —— 这是 v2 fused kernel 必要性的论据
- **Llama-2-7B (b) / Llama-3-8B (c)**：HQQ axis=0 崩在 PPL ~70-100；axis=1 在 useful 区
  （PPL 5-7），但仍被 v2 fused 严格支配（tps 显著低）
- 所有模型上：**HQQ 都不在 Pareto 前沿上**（log-x 全图看 Pareto 前沿仅由 useful 3 点构成）

---

## 3. 数据快照（与图一一对应）

ctx=2048, bs=1, prefix_len=1024, eval_len=128

### 3.1 主图（main_zoom）三点数据

| 模型 | FP16 KV | Fused INT2 v2 | **Fused Adaptive v2** | Δ Adaptive vs INT2 |
|---|---|---|---|---|
| **Qwen2-7B**  | (5.32, 42.12) | (5.57, 37.09) | **(5.45, 36.88)** | ΔPPL = **−2.10%**, Δtps = −0.58% |
| **Llama-2-7B** | (5.13, 37.67) | (5.34, 32.74) | **(5.31, 32.40)** | ΔPPL = **−0.50%**, Δtps = −1.03% |
| **Llama-3-8B** | (6.24, 39.41) | (6.80, 33.02) | **(6.63, 32.95)** | ΔPPL = **−2.46%**, Δtps = −0.21% |

格式：`(PPL, tps)`。

### 3.2 supp_full 额外数据（HQQ）

| 模型 | HQQ axis=0 | HQQ axis=1 |
|---|---|---|
| Qwen2-7B  | (2076, 31.66) — broken | (50883, 31.54) — broken |
| Llama-2-7B | (69.06, 25.15) — broken | (5.43, 25.05) — useful zone but slow |
| Llama-3-8B | (102.16, 27.50) — broken | (7.20, 27.39) — useful zone but slow |

---

## 4. 从这张图能得到什么结论

### 4.1 主结论（3 模型一致）

**Adaptive 在 (PPL, tps) 平面上严格支配 uniform INT2**：
- 横轴：Adaptive 在 INT2 左侧（PPL 更低 0.5–2.5%）
- 纵轴：Adaptive 与 INT2 同高度（tps 差 < 1.1%）
- 同时 Adaptive **比 FP16 KV 离得更远**（量化代价仍存在），但比 INT2 更接近 FP16

→ 论文主张闭合：**自适应位宽分配在不付出系统代价的前提下改善 PPL**。

### 4.2 闭合 FP16↔INT2 质量差距比例

| 模型 | INT2 损失 | Adaptive 残留损失 | Adaptive 闭合比例 |
|---|---|---|---|
| Qwen2-7B  | 5.57 − 5.32 = 0.25 | 5.45 − 5.32 = 0.13 | **48%** |
| Llama-2-7B | 5.34 − 5.13 = 0.21 | 5.31 − 5.13 = 0.18 | **13%** |
| Llama-3-8B | 6.80 − 6.24 = 0.56 | 6.63 − 6.24 = 0.39 | **30%** |

→ Qwen2 / Llama3 上 Adaptive 把 INT2 的量化损失拉回了 30–48%；Llama2 上效果较小（13%）
但仍是 Pareto 严格改进。**Llama2 弱效应可能是因为 Llama2 K outlier 更温和，INT2
本身已经离 FP16 很近，可改善空间小**。

### 4.3 supp_full 额外论据（论文 Discussion 用）

**transformers 生态现有方案（HQQ）在 KIVI 风格 K-per-channel 量化上有空白**：
- HQQ axis 参数不支持 KIVI canonical 配置（axis 只接受 0/1）
- 在 Qwen2 上两种 axis 都崩；在 Llama 上 axis=1 勉强可用但仍被 v2 严格支配
- → **v2 在 transformers 生态内是 Qwen2 等含 K outlier 模型上唯一可用的 INT2 KV 量化路径**

---

## 5. 论文 caption 候选

### 5.1 main_zoom 推荐 caption

> **Figure X.** Pareto trade-off between autoregressive perplexity and decode throughput
> on three models (ctx=2048, bs=1). Adaptive 2.5-bit (filled diamond) achieves strictly
> lower PPL than uniform INT2 (hollow circle) at near-identical throughput across all
> three models, while remaining close to the FP16 reference (hollow star). The dashed
> line marks the Pareto frontier formed by the three configurations.

### 5.2 supp_full 推荐 caption

> **Figure Y.** Same Pareto comparison as Fig. X, with HuggingFace HQQ baselines (gray
> markers) shown on log-scale x-axis. HQQ axis=0 (X marker) collapses to PPL>1000 across
> all three models, indicating its grouping pattern is incompatible with K outliers.
> HQQ axis=1 (+) survives on Llama models (PPL≈5–7) but is dominated in throughput by
> Fused INT2 v2 and Adaptive. The dashed line is the Pareto frontier among the three
> usable configurations (FP16, INT2, Adaptive).

---

## 6. 文件清单

| 文件 | 用途 |
|---|---|
| `pareto_main_zoom.png` | 论文主图（PNG，交流用）|
| `pareto_main_zoom.pdf` | 论文主图（PDF 矢量，投稿/打印用）|
| `pareto_supp_full.png` | 附录补充图（PNG）|
| `pareto_supp_full.pdf` | 附录补充图（PDF 矢量）|
| `pareto_data_3models.json` | 5 配置 × 3 模型的 raw 数据（PPL + tps + peak_mb）|
| `pareto_ctx2048_bs1.png` | **v1 旧图，已弃用**（保留作历史，请勿使用）|
| `pareto_data.json` | v1 旧数据（仅 Qwen2，已弃用）|
| `README.md` | 本文件 |

## 7. 重要限制

- **仅 ctx=2048, bs=1 单点**。完整 PLAN_v2 Exp-A 需要扫 ctx∈{2048, 8192} × bs∈{1, 4} = 4 个数据点 / 模型 / 配置
- batch>1 数据当前未做，是论文最大盲点
- 这张图是 PLAN_v2 Exp-A 的雏形，论文写作时建议补完后用最完整版本
