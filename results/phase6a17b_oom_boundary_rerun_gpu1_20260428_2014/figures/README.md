# Phase 6A.17b Corrected Figures

> 由 [`experiments/step6a17b_plot_corrected.py`](../../../experiments/step6a17b_plot_corrected.py) 生成
> 数据来源：Phase 6A.17 主 grid + Phase 6A.17b cold-start 修正

---

## 1. 文件清单

| 文件 | 替代 | 论文用途 |
|---|---|---|
| `fig_oom_map_corrected.{png,pdf}` | 替代 `phase6a17_*/figures/fig3_oom_map` | §4.5.4 OOM Boundary Analysis |
| `fig_speedup_corrected.{png,pdf}` | 替代 `phase6a17_*/figures/fig2_speedup_vs_hqq` | §4.5.3 Speedup over HQQ |

---

## 2. 修正了什么

### 2.1 fig_oom_map_corrected

**Llama-2-7B panel 第 6 列 (ctx=8192, bs=4)**：

| 行 | 原 6A.17（污染）| **修正后** |
|---|---|---|
| FP16 KV | OOM | **OOM**（真）|
| HQQ | OK 12 | OK 12 |
| Triton INT4 | OOM | **OK 21** ← 红→绿 |
| Triton Adaptive | OK 22 | OK 22 |
| Triton INT2 | OOM | **OK 22** ← 红→绿 |

### 2.2 fig_speedup_corrected

**Llama-2-7B (ctx=8192, bs=4) 行**：

| 列 | 原 6A.17 | **修正后** |
|---|---|---|
| INT4 vs HQQ | "—" | **+77%** ← 新数据 |
| Adaptive vs HQQ | "—"（INT4/INT2 OOM 时不能算）| **+84%** |
| INT2 vs HQQ | "—" | **+87%** ← **新最强单点** |

---

## 3. 论文章节使用

### §4.5.3 Speedup over HQQ Baseline（必更新）

> "**Figure Y (fig_speedup_corrected)** quantifies our Triton backend's speedup
> over the HuggingFace HQQQuantizedCache Python baseline across the (ctx, bs)
> grid. The peak speedup is **+86.8% at (ctx=8192, batch=4) on Llama-2-7B**
> (Triton INT2 21.93 vs HQQ 11.74 tps), demonstrating that our advantage grows
> at the most demanding workloads."

### §4.5.4 OOM Boundary Analysis（必更新）

> "**Figure Z (fig_oom_map_corrected)** shows the success/OOM boundary across
> the full grid. On Llama-2-7B at the most demanding configuration (ctx=8192,
> batch=4) on a 24 GB GPU, FP16 KV runs out of memory (analytical KV cache
> 17 GB exceeds budget). All three Triton sub-FP16 quantization configurations
> complete: INT4 at 19.7 GB peak (20.77 tps), Adaptive 2.5-bit at 18.1 GB peak
> (21.63 tps), and INT2 at 17.6 GB peak (21.93 tps). Peak memory **strictly
> orders by bit-width**, validating the analytical KV memory model. Our Triton
> INT2 is +86.8% faster than the HQQ Python baseline at this boundary point."

### §Limitations（必加 fragmentation 诚实声明）

> "Initial measurements at the OOM boundary using a single-process configuration
> sweep showed apparent INT4 and INT2 OOM patterns, which we traced to PyTorch
> caching allocator fragmentation across configurations and external GPU
> contention from other tenants on a shared multi-tenant GPU. Re-measurements
> using independent cold-start subprocesses on a fully-available GPU show
> peak memory strictly follows the bit-width ordering. We report the corrected
> measurements (Phase 6A.17b) in Figure Z; the original (Phase 6A.17) data
> for cells outside the OOM boundary remains valid."

---

## 4. 怎么读这些图

### 4.1 fig_oom_map_corrected

布局：1 行 × 3 列（Qwen2 / Llama-2 / Llama-3 各一个 panel）。
每 panel：行 = 5 配置，列 = 6 (ctx, bs)。
- **绿色** = 跑通（数字 = tps）
- **红色** = OOM
- **灰色** = SKIP（Qwen2 × HQQ）

**关键看点**：
- **Llama-2 panel 第 6 列**：FP16 红、HQQ 绿、INT4 绿（新）、Adaptive 绿、INT2 绿（新）
  - 所有 Triton 量化都跑通，FP16 真 OOM
- **Qwen2 panel 第 6 列**：全红（Qwen2-7B + bs=4 + ctx=8192 在 24GB 上真 OOM）
- **Llama-3 panel**：6 cells 全绿（Llama-3 GQA 紧凑，长 ctx 大 batch 仍可跑）

### 4.2 fig_speedup_corrected

布局：1 行 × 2 列（Llama-2 / Llama-3，Qwen2 排除因 HQQ 跳过）。
每 panel：行 = (ctx, bs)，列 = 3 个 Triton 配置，cell = `(triton_tps / hqq_tps - 1) × 100%`。

**关键看点**：
- **Llama-2 (8192, 4) 整行**：INT4 +77%、Adaptive +84%、**INT2 +87%** ← 新最强
- 加速比随 (ctx, bs) 增大而增大
- Llama-2 加速比 > Llama-3（Llama-2 无 GQA，HQQ Python overhead 更显著）

---

## 5. 重新生成

```bash
python experiments/step6a17b_plot_corrected.py \
    --main_dir results/phase6a17_system_full_grid_20260428_1557 \
    --rerun_dir results/phase6a17b_oom_boundary_rerun_gpu1_20260428_2014
```
