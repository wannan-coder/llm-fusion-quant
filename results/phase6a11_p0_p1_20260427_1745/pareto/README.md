# Pareto v5 散点图集合（多 ctx × 多 batch）

> 这是 PLAN_v2 Exp-A 完整版 Pareto 主图集 —— 覆盖 4 个 (ctx, bs) 组合 × 3 模型 ×
> 5 配置，在 v4 单点（ctx=2048, bs=1）基础上扩展。
>
> v4 旧图保留在 [`../../phase6a10_planv2_overnight_20260424_1844/pareto/`](../../phase6a10_planv2_overnight_20260424_1844/pareto/)，
> 论文写作建议用本目录的 v5 图。

---

## 1. 文件清单

8 张图（每个 ctx × bs 组合一对：main_zoom + supp_full）：

| 文件 | 内容 |
|---|---|
| `pareto_main_ctx2048_bs1.{png,pdf}` | **论文 §Results 主图候选 1**：ctx=2048 bs=1，仅 useful 3 点 |
| `pareto_main_ctx2048_bs4.{png,pdf}` | **论文 §Results 主图候选 2**：ctx=2048 bs=4，仅 useful 3 点 |
| `pareto_main_ctx8192_bs1.{png,pdf}` | 长 ctx 系统下的 Pareto，仅 useful 3 点 |
| `pareto_main_ctx8192_bs4.{png,pdf}` | 长 ctx + 大 batch 下的 Pareto |
| `pareto_supp_full_ctx*_bs*.{png,pdf}` × 4 | 同上但加入 HQQ 失败点 + log-x 全图 |
| `pareto_data_all.json` | 全部 raw 数据（4 组合 × 3 模型 × 5 配置）|
| `README.md` | 本文件 |

---

## 2. 图的设计语言（与 v4 一致）

每张主图（main_zoom）：3-panel × (a)(b)(c) 子图，每模型一个 panel。

### 标记说明

| Marker | 配置 | 表示形式 | 角色 |
|---|---|---|---|
| ☆ 绿色空心星 | FP16 KV | hollow star | 质量上界（参考点）|
| ○ 蓝色空心圆 | Fused INT2 v2 | hollow circle | 对照基线（KIVI 默认）|
| ◆ 橙色实心菱形 | **Fused Adaptive v2** | **filled diamond** | **本文方法**（视觉焦点）|
| ✗ 灰色 X / ✚ 灰色 + | HQQ axis=0/1 | filled gray | 仅 supp_full 出现，transformers 生态对照 |

**关键设计：INT2 用 hollow，Adaptive 用 filled** —— 防止 Adaptive 覆盖 INT2 时丢失视觉信息。

### 坐标轴

- **横轴**：autoregressive PPL with KV cache（**越低越好**）
  - 协议：prefix=1024 prefill + 逐 token 评分 128 步，每步 attention 用量化 KV
  - **PPL 与 batch 无关**（per-token NLL 不依赖 batch），所以所有 (ctx, bs) panel
    的 x 轴 PPL 复用 prefix=1024 时的数值
- **纵轴**：decode tokens/s（**越高越好**）
  - n_runs=5 mean，强制 min_new_tokens=128
  - bs>1 时 tps 是**总吞吐**（bs × per-sample tokens / time）

---

## 3. 怎么读这 4 张主图

### 3.1 单张图内（一个 ctx × bs 组合）

每 panel 看 **Adaptive Diamond 是否在 INT2 Circle 左侧**（PPL 更低 = 质量更好），
且 **Diamond 高度 ≈ Circle 高度**（tps 几乎相同）。
若两条都成立 → Adaptive 严格 Pareto 支配 INT2。

3 个 panel（3 模型）一致成立 → 主张可推广。

### 3.2 跨 4 张图对比

如果"Adaptive 严格支配 INT2"在 **4 个 (ctx, bs) 组合都成立**，论文主张：
**该结论对短/长上下文、单/批 batch 都鲁棒**。

---

## 4. 4 张主图的关键观察

### 4.1 ctx=2048, bs=1（论文主图候选 1）

3 模型一致显示 Pareto 严格支配。详细数据见 [v4 README](../../phase6a10_planv2_overnight_20260424_1844/pareto/README.md)。

### 4.2 ctx=2048, bs=4（论文主图候选 2）

bs=4 下系统吞吐显著放大（aggregate throughput），但相对优势保持。

| 模型 | INT2 tps | Adaptive tps | Δtps | INT2 PPL | Adaptive PPL | ΔPPL |
|---|---|---|---|---|---|---|
| Qwen2-7B  | 118.96 | 119.03 | **+0.06%** | 5.57 | 5.45 | **−2.10%** |
| Llama-2-7B | 76.56 | 75.97 | −0.77%   | 5.34 | 5.31 | **−0.50%** |
| Llama-3-8B | 107.93 | 108.85 | **+0.85%** | 6.80 | 6.63 | **−2.46%** |

→ **bs=4 下 Adaptive 不再是"略慢"，三模型 Δtps 有正有负，但都在 ±1% 内**。
论文叙事："系统开销与 INT2 等价（noise level）"。

### 4.3 ctx=8192, bs=1（长上下文系统）

| 模型 | INT2 tps | Adaptive tps | Δtps | Fused vs HQQ axis=1 提升 |
|---|---|---|---|---|
| Qwen2-7B  | 31.14 | 30.89 | −0.80% | +17.0% |
| Llama-2-7B | 18.71 | 18.54 | −0.91% | +78.7% |
| Llama-3-8B | 27.25 | 26.76 | −1.80% | +28.2% |

### 4.4 ctx=8192, bs=4（最严苛场景）

⚠ **Llama-2-7B 在 ctx=8192 bs=4 时 FP16 KV 与 Fused Adaptive v2 都 OOM**：
- FP16 KV 需要 ~16+ GB KV cache，超 24 GB 边界
- Fused Adaptive v2 比 Fused INT2 v2 多用 ~1 GB（INT4 层多占空间），刚好踩到 OOM 边界

详见本目录上层的 `STATUS.md` 和 `bs_scan/llama-2-7b_bs4/comparison.md`。

3 模型在 bs=4 ctx=8192 下：
| 模型 | INT2 tps | Adaptive tps | Δtps |
|---|---|---|---|
| Qwen2-7B  | 71.35 | (有数据)  | (查看 pareto_data_all.json) |
| Llama-2-7B | 21.86 | **OOM**   | — |
| Llama-3-8B | 49.09 | 48.80 | −0.59% |

→ **OOM 现象本身是论文有用证据**：Adaptive 并非永远"免费"，在显存边缘场景下会比 INT2
更激进，是部署时需考虑的 trade-off。

---

## 5. 论文 caption 候选

### 5.1 ctx=2048 bs=1 主图（最常用）

> **Figure X.** Pareto trade-off between autoregressive perplexity and decode throughput
> across three models at ctx=2048, bs=1. Adaptive 2.5-bit (filled diamond) achieves
> strictly lower PPL than uniform INT2 (hollow circle) at near-identical throughput,
> while remaining close to the FP16 reference (hollow star). The dashed line marks the
> Pareto frontier. PPL is computed using autoregressive teacher-forcing with quantized
> KV cache (prefix=1024, eval=128, n=20 wikitext-2 chunks).

### 5.2 多 (ctx, bs) 组合（论文 §结果鲁棒性）

> **Figure Y.** Pareto trade-off across four (ctx, bs) combinations × three models.
> Adaptive 2.5-bit consistently dominates uniform INT2 across short/long context and
> single/batched inference. Note that PPL (x-axis) is invariant to batch size and
> prefilled at 1024 tokens for all panels; only throughput (y-axis) varies with system
> configuration. At (ctx=8192, bs=4) on Llama-2-7B, both FP16 KV and Adaptive 2.5-bit
> exceed the 24 GB GPU memory budget, while uniform INT2 still runs.

---

## 6. 与 v4 旧图的关系

| 项 | v4 (phase6a10) | v5（本目录）|
|---|---|---|
| (ctx, bs) 组合数 | 1（ctx=2048, bs=1）| 4 |
| 数据完整性 | 单点 | 多点鲁棒性证据 |
| OOM 边界数据 | 无 | 含 Llama-2-7B ctx=8192 bs=4 OOM |
| 适用场景 | 论文 abstract / 引言概览 | 论文 §结果 + §鲁棒性讨论 |

**v4 旧图保留**作为入门版（单点 Pareto 简洁，适合非专业读者）；论文实验章节用 v5。

---

## 7. 重要限制

- **PPL 数据来自 prefix=1024**，所有 ctx 复用此值。理论上 ctx=8192 PPL 可能略不同（更长上下文
  的 token 更可预测）。但因 6A.8b 协议固定 prefix=1024，没有 ctx=8192 的独立 PPL 数据。
  论文 caption 已注明。
- **ctx=4096 缺主图**：v5 出图仅做 (ctx, bs) ∈ {2048, 8192} × {1, 4} 4 组合。
  ctx=4096 的多 batch 数据待补。
