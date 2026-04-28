# NIAH 长 ctx 热图集合说明（Phase 6A.14c）

> 仅 Qwen2-7B，ctx={16384, 32768}。
> **三张图**（PNG + PDF 双格式），由 `experiments/step6a14_niah_plot.py` 复用生成。

---

## 1. 文件清单

| 文件 | 用途 |
|---|---|
| `heatmap_grid_3models.{png,pdf}` | 主图：1 行 × 3 列（仅 Qwen2-7B 一个模型）|
| `heatmap_diff_adaptive_vs_int2.{png,pdf}` | Δaccuracy 差值图（全 0，因为都满分）|
| `heatmap_per_model_qwen2-7b.{png,pdf}` | 同主图（仅 Qwen2-7B 单模型）|

---

## 2. 怎么读这些图

### 2.1 主图 / 单模型图

3 个 panel（FP16 / INT2 / Adaptive）：

- 每个 panel 都是**全绿色满 1.00 的 grid**（2 ctx × 5 depth = 10 cells）
- 没有任何 cell 显示退化 → 三配置在长 ctx 都完美保留 NIAH 能力

### 2.2 差值图（heatmap_diff_adaptive_vs_int2）

- 整张图全白色（Δ ≈ 0），因为 INT2 和 Adaptive 都满分
- **白色 = 持平**，没有红蓝差异
- 这本身是论文证据："Adaptive 不退化"，但不是"Adaptive 严格优"

---

## 3. 对论文的意义

### ✅ 强证据（要写）

> "Both uniform INT2 and Adaptive 2.5-bit achieve 100% NIAH retrieval accuracy on
> Qwen2-7B at context lengths up to 32K, demonstrating that v2 KIVI-style quantization
> is safe for long-context deployment."

### ❌ 不能写

不能基于本结果写"Adaptive 优于 INT2 在长 ctx 下"——数据上没有差距。

### 🔁 与短 ctx NIAH (6A.14) 的对照

| ctx | INT2 vs Adaptive 差距 |
|---|---|
| 8K | Qwen2-7B +1.7%（1 cell 0.67 → 1.00）|
| 16K | 0% （都 1.00）|
| 32K | 0% （都 1.00）|

→ **短 ctx 上偶发 1 个 cell 差异，长 ctx 反而都满分** —— 反映 NIAH 任务本身不是 Adaptive
优势的最佳测试场地。论文用 PPL 作主指标，NIAH 作 safety check 即可。

---

## 4. 重要限制

- Qwen2-7B 在 NIAH 上"过强"：可能因为它的长 ctx 训练数据多
- 单 needle 任务太简单
- 改用 multi-needle / RULER 可能能区分配置（未做，列入 future work）
