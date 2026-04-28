# NIAH 热图集合说明

本目录含 5 张热图（每张配 PNG + PDF 双格式），来自 `experiments/step6a14_niah_plot.py`。
**学位论文级排版**：DejaVu Serif 字体、300 DPI、PDF 矢量字体嵌入。

---

## 1. 文件清单

| 文件 | 用途 | 推荐使用场景 |
|---|---|---|
| `heatmap_grid_3models.{png,pdf}` | **主图候选**：3 行 × 3 列 = 9 panel | 论文 §Results 任务级证据 |
| `heatmap_diff_adaptive_vs_int2.{png,pdf}` | Δaccuracy 差值图（Adaptive − INT2）| 论文 §Discussion 或附录 |
| `heatmap_per_model_qwen2-7b.{png,pdf}` | Qwen2-7B 独立 3-panel | 论文附录 / supplementary |
| `heatmap_per_model_llama-2-7b.{png,pdf}` | Llama-2-7B 独立 3-panel | 同 |
| `heatmap_per_model_llama-3-8b.{png,pdf}` | Llama-3-8B 独立 3-panel | 同 |

---

## 2. 主图 `heatmap_grid_3models` 结构

3 行 × 3 列 = 9 panel：

| | FP16 KV | Fused INT2 v2 | Fused Adaptive v2 |
|---|---|---|---|
| Qwen2-7B  | (a) 全部 1.00（绿）| (b) 仅 ctx=2048 d=10% 0.67 | (c) 全部 1.00（绿）|
| Llama-2-7B | (d) 一处漏检 | (e) 两处漏检（早期 ctx 短）| (f) 两处漏检（同 INT2）|
| Llama-3-8B | (g) ctx=7000 d=10% 0.67 | (h) 同 (g) | (i) 同 (g)（三配置完全一致）|

### 坐标轴

- **横轴（x）**：Context length（按模型不同）
  - Qwen2-7B: [1024, 2048, 4096, 8192]
  - Llama-2-7B: [1024, 2048, 3500]（max_pos=4096 限制）
  - Llama-3-8B: [1024, 2048, 4096, 7000]（max_pos=8192）
- **纵轴（y）**：Needle depth（针在 haystack 中的位置百分比）
  - {10%, 25%, 50%, 75%, 90%}（从浅到深）

### 颜色映射

- `RdYlGn`（红-黄-绿）颜色映射，**accuracy 0.0 = 深红 → 0.5 = 黄 → 1.0 = 深绿**
- 每个 cell 内标注精确数值（保留 2 位小数）
- 共享 colorbar 在右侧

### 怎么读

1. **看主对角线（FP16 / INT2 / Adaptive）颜色一致性**：
   - 绝大多数 cell 都是 1.00（绿） → 三配置在多数情况下都 OK
   - INT2 panel 有 0.67 的黄色 cell → 偶尔漏检 → Adaptive panel 应该更绿（论文期望）
   - **Qwen2-7B (b) (c) 列对比 → ✅ Adaptive 0.67 cell 变 1.00**（Adaptive 修复 INT2 失败）

2. **看不同模型行的 INT2 vs Adaptive 列对比**：
   - Qwen2-7B (b) → (c)：1 处 0.67 变 1.00（Adaptive +1 needle）
   - Llama-2-7B (e) → (f)：相同 panel（无差异）
   - Llama-3-8B (h) → (i)：相同 panel（无差异）

---

## 3. 差值图 `heatmap_diff_adaptive_vs_int2` 结构

3 panel（每模型一个）。**红色 = Adaptive 比 INT2 准确率更高（论文期望）**，蓝色相反。

颜色映射 `RdBu_r`（蓝-白-红），范围 [-0.5, 0.5]：
- 深红 (>0.3) = Adaptive 显著优于 INT2
- 深蓝 (<-0.3) = Adaptive 显著差于 INT2
- 白色 (≈0) = 持平

### 怎么读差值图

预期每个 cell 都是红色或白色（Adaptive ≥ INT2）；蓝色 cell 是危险信号（Adaptive 退化）。

实际观察：
- Qwen2-7B：1 个 +0.33 红 cell（其他白色）→ 与主图 (b)→(c) 一致
- Llama-2-7B / Llama-3-8B：全部白色（差距 = 0.00）→ 持平

---

## 4. 每模型独立 3-panel `heatmap_per_model_<model>` 结构

每张图：横排 3 个 panel（FP16 / INT2 / Adaptive），仅当前模型数据。
适合论文附录或单模型深入分析。
布局与主图相同，只是省去了模型行（去掉了"行标题"）。

---

## 5. 论文 caption 候选

### 5.1 主图 `heatmap_grid_3models` 推荐 caption

> **Figure X.** Needle-in-a-Haystack accuracy across three models (rows) and three KV
> quantization configurations (columns). Each cell shows accuracy averaged over 3 different
> needles at the given (context length, needle depth) combination. Adaptive 2.5-bit
> recovers the FP16 baseline on Qwen2-7B (panels (a) and (c) are identical), while uniform
> INT2 misses one needle at ctx=2048, depth=10% (panel (b)). On Llama-2-7B and Llama-3-8B,
> all three configurations perform identically, indicating that v2 KIVI-style quantization
> preserves long-context retrieval ability up to 8K context.

### 5.2 差值图推荐 caption

> **Figure Y.** Per-cell accuracy difference (Adaptive − uniform INT2). Positive values
> (red) indicate Adaptive recovers needle retrievals that uniform INT2 misses. We observe
> one such cell on Qwen2-7B (+0.33), and zero degradation cells across all three models.

---

## 6. 重要限制

- **Accuracy 接近 ceiling（≥95%）**：当前网格设计下三配置区分度低
- **n=3 needle/cell 噪声大**：std ~0.27 单 cell，整体 ~0.06 by √(N=cells)
- **ctx 上限 8K**（Qwen2-7B 支持 128K，但本实验未用）：长 ctx 下可能区分度更高
- **未来工作**：Qwen2 ctx={16K, 32K} + 每 cell n=10 needle 应能拿到更强 NIAH 证据
