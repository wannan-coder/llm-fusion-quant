# Phase 6A.18 — Pareto v6 with INT4 (Figures)

> 由 [`experiments/step6a18_pareto_plot_v6.py`](../../../experiments/step6a18_pareto_plot_v6.py) 生成（PNG + PDF 双格式，中文标题/坐标轴 + 英文配置 ID legend）。

---

## 0. 这些图为什么存在（论文章节驱动的需求）

> **顶层研究动机（领域 → 问题 → 解决 → 效果）见 [`docs/thesis_motivation.md`](../../../docs/thesis_motivation.md)。**
> 本节只列出每张图回应顶层动机的哪个具体论点。


| 图 | 论文章节 | 这张图回答的问题 |
|---|---|---|
| `pareto_main_ctx2048_bs4.png` ★ | §Results 主图 | 在 (PPL, tps) 平面上 Adaptive 是否严格优于 uniform INT2？INT4 在哪个位置？|
| `pareto_main_ctx8192_bs4.png` ★ | §Memory boundary 杀手单点 | 24 GB GPU + 长 ctx + bs=4 边界场景，FP16 还能跑吗？sub-4-bit 量化各档位都能跑通吗？|
| `pareto_main_ctx2048_bs1.png` | §Results 基础对照 | bs=1 短 ctx 这个最简单场景下 frontier 形态如何？|
| `pareto_main_ctx8192_bs1.png` | §Long-context | 长 ctx 下 4 个配置的 tps gap 是否仍然 ≤5%？|
| `pareto_supp_full_*.png` × 4 | 附录 / §HQQ baseline failure | transformers 内置 HQQ QuantizedCache 是否能做出可用的 INT2 KV 量化？|

→ 没有这些图，论文 §Results、§Memory boundary、§Appendix HQQ baseline 三个章节都缺核心证据图。

---

## 1. 文件清单（16 张图，4 (ctx, bs) × 2 mode）

| 文件 | 论文位置 | 内容 |
|---|---|---|
| `pareto_main_ctx2048_bs1.{png,pdf}` | §Results 基础对照 | 4 useful 配置，linear x |
| **`pareto_main_ctx2048_bs4.{png,pdf}`** | **§Results 主图（推荐）** | bs=4 下 frontier 最干净 |
| `pareto_main_ctx8192_bs1.{png,pdf}` | §Long-context | 长 ctx 下 4 配置 tps gap 仍 ≤5% |
| **`pareto_main_ctx8192_bs4.{png,pdf}`** | **§Memory boundary（杀手单点）** | Llama-2 panel：FP16 OOM、3 个 Triton 量化都跑通 |
| `pareto_supp_full_ctx*.{png,pdf}` × 4 | 附录 | log-x scale + HQQ 失败点 |

---

## 2. 怎么读这些图

### 2.1 横轴 / 纵轴 / 视觉编码

- **x 轴**：自回归 PPL with KV cache（**越低越好**）
  - main 图：linear scale
  - supp full 图：log scale，让 HQQ 失败点（PPL 几十万）和 useful 配置在同图上能并存
- **y 轴**：解码吞吐 tokens/s（**越高越好**）
- **左上角 = 最优**（高吞吐 + 低 PPL）

### 2.2 配置颜色 / 标记

| 配置 | 颜色 | 标记 | 含义 |
|---|---|---|---|
| FP16 KV | 灰 `#777777` | 大空心 *（size=320）| KV 量化的质量上界 |
| **Fused INT4 v2** | **蓝 `#0072B2`** | **filled square** | KV 几乎无损（≤0.6% PPL vs FP16）但占 60% 多内存 |
| **Fused Adaptive v2 (ours)** | **绿 `#009E73`** | **filled diamond + 黑边**（强调） | **本文方法**，2-3 bit regime 内 Pareto 中间档 |
| Fused INT2 v2 | 橙 `#D55E00` | hollow circle（粗线） | KIVI 默认 baseline（uniform INT2） |
| HQQ axis=0 | 红 `#B22222` | filled X | 仅 supp 出现，failure case |
| HQQ axis=1 | 暗红 `#8B0000` | filled P | 仅 supp 出现，failure case |

**legend 说明**：legend 中"Fused INT4 v2"等保留英文，因为它们是代码层 config_key（见 [`quantization/kivi/patch.py`](../../../quantization/kivi/patch.py)），与 JSON 数据文件 key 一致；改成中文反而割裂。

灰色虚线连线 = Pareto frontier（按 PPL 升序连接 4 个 useful 点）。

### 2.3 主图（zoom 模式）的关键看点

1. **绿钻石（Adaptive）应该在 蓝方块（INT4）与 橙圆（INT2）之间**：PPL 介于两者之间，
   tps 与 INT2 几乎一致 → 论文叙事："在 2-3 bit memory regime 内，sensitivity-aware
   allocation 严格优于 uniform INT2"
2. **FP16 灰星 ≈ 蓝方块（INT4）**：PPL 几乎重叠（差 ≤0.6%），但 INT4 tps 略低 → 论文叙事：
   "INT4 KV 几乎无损"（这是触发论文叙事重定位的物理证据）
3. **frontier 单调**：PPL 越低 tps 应越高（或同 tps PPL 更低）→ Pareto 严格支配

### 2.4 Supp full 图（含 HQQ 失败）的关键看点

1. **HQQ 红 X / P 在远 x 轴右侧**：PPL 数量级落后（Qwen2 axis=0 = 2076，axis=1 = 50883；
   Llama axis=0 数十）→ 论文叙事：transformers 生态的 HQQ baseline 不能做真 KIVI K-per-channel
2. **Llama-2 / Llama-3 axis=1 PPL 接近 useful 区**（5.43 / 7.20）：因为 Llama K outlier 温和，
   axis=1（沿 head_dim 分组的 V-style）也勉强可用，但 Triton v2 仍更好 → 解释为什么 v2 必要

---

## 3. 关键 panel 解读（对应论文章节直接 cite）

### 3.1 `pareto_main_ctx2048_bs4.png`（§Results 推荐主图）

| 模型 | 4 点位置（PPL → tps） | 想说的话 |
|---|---|---|
| Qwen2-7B   | FP16 (5.32, 133) → INT4 (5.33, 120) → **Adaptive (5.45, 121)** → INT2 (5.57, 121) | Adaptive 严格支配 INT2，K outlier 显著模型上改善 −2.1% |
| Llama-2-7B | FP16 (5.13, 125) → INT4 (5.13,  74) → **Adaptive (5.31,  76)** → INT2 (5.34,  76) | K outlier 温和，PPL 改善仅 −0.5% 但 tps 同 |
| Llama-3-8B | FP16 (6.24, 119) → INT4 (6.27, 111) → **Adaptive (6.63, 109)** → INT2 (6.80, 108) | Adaptive 改善 −2.5%（最强）|

**论文一句话**：Adaptive (绿钻石) 在 (PPL, tps) 平面相对 uniform INT2 (橙圆) 严格 Pareto
支配，同时与 INT4 形成"质量 vs memory" trade-off 中间档。

### 3.2 `pareto_main_ctx8192_bs4.png`（§Memory boundary 杀手单点）

| 模型 | 状态 |
|---|---|
| Qwen2-7B | 全部 OOM（24 GB GPU 上 Qwen2 此 cell 整体超卡）→ panel 显示 "无数据" |
| **Llama-2-7B** | **FP16 OOM；INT4/Adaptive/INT2 都跑通**（peak: 19.7 / 18.1 / 17.6 GB）| ⭐ **杀手单点**
| Llama-3-8B | 4 个配置全跑通（GQA-8 KV 体积小） |

**论文一句话**：在 24 GB 边界场景，FP16 KV 不可行，但 sub-4-bit Triton 路径全部跑通；
INT4 (19.7 GB) 提供质量上界，Adaptive (18.1 GB) 是 Pareto 中间档，INT2 (17.6 GB) memory 最省。

### 3.3 `pareto_supp_full_ctx2048_bs1.png`（§Appendix HQQ failure）

- Qwen2 panel：HQQ axis=0 → PPL=2076；axis=1 → PPL=50883（log-x 上明显在右侧两个数量级外）
- Llama-2 panel：axis=0 → PPL=69；axis=1 → PPL=5.43（接近 useful 区，Llama K outlier 温和）
- Llama-3 panel：axis=0 → PPL=102；axis=1 → PPL=7.20（同上）

**论文一句话**：transformers 内置 HQQ QuantizedCache 的两个 axis 设置都不能给 Qwen2 做出
可用的 INT2 KV 量化，证明本文 Triton K-per-channel 实现填补了生态空白。

---

## 4. 数据 raw 文件

- [`../pareto_data_all.json`](../pareto_data_all.json) — 全部 raw 数据，4 (ctx, bs) × 3 model × {useful, hqq_supp}
- 各 cell schema：`{label, ppl, tps}`

---

## 5. 与 v5 旧图的关系

旧 v5 输出位于 [`results/phase6a11_p0_p1_20260427_1745/pareto/`](../../phase6a11_p0_p1_20260427_1745/pareto/)，**保留**（用作 v5/v6 数据演化对照）。
**论文以 v6 (本目录) 为准**——v6 多了 INT4 维度（论文叙事的核心依据）且系统数据更干净
（6A.17 统一 + 6A.17b 修正）。

---

## 6. 论文写作素材（英文，可直接抄进 LaTeX）

> 这部分是为论文写作准备的英文片段，与上面的中文说明对应。论文（如果是英文 venue）写作时
> 直接 copy。

### §Results 主图 caption

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/pareto_main_ctx2048_bs4.pdf}
  \caption{Pareto frontier on (PPL, decode tps) plane at ctx=2048, bs=4.
  Adaptive 2.5-bit (green diamond) Pareto-dominates uniform INT2 (orange circle)
  on all three models, while INT4 (blue square) provides a near-FP16 quality
  upper bound at the cost of 60\% more KV memory. PPL is batch-independent.}
  \label{fig:pareto_main}
\end{figure}
```

### §Memory boundary discussion

> "On Llama-2-7B with ctx=8192 bs=4 on a 24 GB GPU, FP16 KV runs out of memory
> while all three Triton sub-4-bit configurations remain feasible (peak memory
> 19.7 / 18.1 / 17.6 GB for INT4 / Adaptive / INT2 respectively), demonstrating
> that the memory savings from KV quantization are essential for serving on
> consumer hardware at long context with batch parallelism."

### §Appendix HQQ baseline

> "Figure ... shows that the HuggingFace HQQ QuantizedCache, the only
> in-tree INT2 KV option, fails catastrophically on Qwen2-7B (PPL > 2000)
> regardless of axis choice, motivating our K-per-channel Triton implementation."
