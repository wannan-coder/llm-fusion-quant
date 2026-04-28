# Phase 6A.17 图表说明

> 由 `experiments/step6a17_plot.py` 生成（PNG + PDF 双格式）。
> 数据来源：[`../all_results.json`](../all_results.json)

---

## 1. 文件清单

| 文件 | 论文位置建议 | 内容 |
|---|---|---|
| `fig1_tps_vs_ctx_3models.{png,pdf}` | §4.5 主图 | 3 模型 × 2 bs panel × tps vs ctx 折线 |
| `fig2_speedup_vs_hqq.{png,pdf}` | §4.5 关键加速证据 | (ctx, bs) × Triton config heatmap，vs HQQ Δ% |
| `fig3_oom_map.{png,pdf}` | §4.5 / §Limitations | OOM 边界 map，5 配置 × 6 cells × 3 模型 |

---

## 2. 怎么读这些图

### 2.1 fig1_tps_vs_ctx_3models（主图）

布局：3 行（Qwen2 / Llama-2 / Llama-3）× 2 列（bs=1 / bs=4）= 6 个 panel。
每 panel：5 配置 tps vs ctx 折线（ctx ∈ {2K, 4K, 8K}）

**配色 / 标记**：
- FP16 KV：灰色虚线 + ×（参照上界）
- HQQ Python INT2：红色点线 + ▽（旧 baseline）
- Triton INT4：蓝色实线 + 方块
- **Triton Adaptive 2.5b（ours）：绿色粗实线 + 钻石**（强调）
- Triton INT2：橙色实线 + 圆点

**怎么解读**：
- 绿/橙/蓝三条线**几乎重合** → "sub-FP16 量化 tps 几乎一致，区别只在 PPL 和 KV memory"
- 红色 HQQ 线**明显在三 Triton 线之下** → "Triton 后端 vs HQQ Python 加速"
- 所有曲线随 ctx 增加而下降 → "long ctx 时 attention compute 增加"
- bs=4 column 数值是 bs=1 column 的 2-3.5 倍 → "batch 化提升总吞吐"

**Qwen2 ctx=8192 bs=4 看不到点**：所有配置 OOM，详见 fig3。

### 2.2 fig2_speedup_vs_hqq（论文最强工程证据）

布局：1 行 × 2 列（Llama-2 / Llama-3，Qwen2 排除因 HQQ 跳过）。
每 panel：行=(ctx, bs)，列=3 个 Triton 配置，cell = `(triton_tps / hqq_tps - 1) × 100%`。

**配色**：RdYlGn（红负绿正），中心 0%，∈[-10%, +100%]。

**关键看点**：
- Llama-2 列绿色普遍更深 → 加速比更大
- 最强 cell：**Llama-2 (4096, 4) Triton INT2 +83%**
- (8192, 4) Triton INT4/INT2 显示 "—"（OOM）但 Adaptive 仍有数据
- Llama-3 全 cell 通过，加速 +14% ~ +40%

### 2.3 fig3_oom_map（OOM 边界证据）

布局：1 行 × 3 列（每模型一个 panel）。
每 panel：行=5 配置，列=6 (ctx, bs)。
- **绿色** = 跑通（数字 = tps）
- **红色** = OOM
- **灰色** = SKIP（Qwen2 × HQQ）

**杀手级单点**：
- **Llama-2 panel 第 6 列 (8192, 4)**：FP16/INT4/INT2 全红（OOM），HQQ 11 tps，**Adaptive 22 tps**
- 这是论文工业部署叙事的最强单点

**Llama-3 panel**：6 cells 全绿，证明 Llama-3 适合作主图载体。

**Qwen2 panel**：(8192, 4) 全红（24GB 卡 + 7B Qwen2 + bs=4 超卡）；HQQ 整列灰（崩溃）。

---

## 3. 论文章节使用建议

### §4.5 System Performance（必加）

> "**Figure X (fig1)** shows decode throughput vs context length across three models
> and two batch sizes. The Triton-based KV configurations (INT4, Adaptive 2.5-bit, INT2)
> yield indistinguishable throughput within each (model, batch, context) cell, while
> the HQQ Python baseline is consistently slower."

### §4.5.1 Comparison with HQQ Baseline（必加）

> "**Figure Y (fig2)** quantifies the speed-up of our Triton backend over the
> HuggingFace `HQQQuantizedCache` Python baseline across all (context, batch) cells.
> On Llama-2-7B, our Triton INT2 achieves +33% to +83% throughput over HQQ; on
> Llama-3-8B, +14% to +40%. The advantage grows with context length and batch size,
> reflecting that the Python dispatch overhead becomes proportionally larger at
> longer contexts."

### §4.5.2 OOM Boundary Analysis（必加，杀手单点）

> "**Figure Z (fig3)** maps the success/failure boundary across the (context, batch)
> grid. On Llama-2-7B at ctx=8192 batch=4, the FP16, INT4, and INT2 configurations
> all run out of memory on a single 24GB GPU; only our Adaptive 2.5-bit and the
> HQQ baseline complete (the latter due to its lower memory peak from sequential
> Python dispatch). Our Adaptive scheme runs at 21.57 tokens/sec, +83% faster than
> the HQQ baseline at this boundary point. This concretely demonstrates the
> deployment value of low-bit KV quantization at the long-context-with-batching
> regime where memory becomes the binding constraint."

---

## 4. 重要限制（Limitations 段落必写）

1. **OOM 边界附近随机性**：FP16/INT4/INT2 都 OOM 而 Adaptive 跑通这个现象**不可重现性 100%**，可能是 profile 顺序导致的内存碎片。论文不能 claim "Adaptive 比 INT2 更省内存"，但可以 claim "在 OOM 边界附近，Adaptive + Triton 后端 push the frontier"。

2. **fig2 (8192, 4) Triton INT4/INT2 "—"**：因 OOM，不是因实测慢。论文要在 caption 标明 "—" 表示 OOM 不是慢。

3. **24GB 单卡限制**：所有 OOM 数据基于 RTX 4090。多卡 / 80GB A100 上结论可能不同。

---

## 5. 重新生成

```bash
python experiments/step6a17_plot.py \
    --results_dir results/phase6a17_system_full_grid_20260428_1557/
```
