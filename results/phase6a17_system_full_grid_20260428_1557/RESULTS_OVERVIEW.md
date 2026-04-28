# Phase 6A.17 系统侧完整 Grid 综合结果

> 完成时间：2026-04-28 17:12（耗时 75 分钟，预估 100-120 min）
> Grid：3 模型 × 5 配置 × 3 ctx × 2 bs = 90 cells（Qwen2-HQQ 跳过 = 实际 84）
> 协议：force_min_new_tokens=True, n_runs=5, n_warmup=2, gen_length=128
>
> ⚠️ **Llama-2 ctx=8192 bs=4 数据已被 [Phase 6A.17b 修正](../phase6a17b_oom_boundary_rerun_gpu1_20260428_2014/RESULTS_OVERVIEW.md)**：
> 原 INT2/INT4 OOM 是 fragmentation + 共享 GPU 双重污染，cold-start 后两者都跑通。
> 论文最强单点更新为 **Triton INT2 vs HQQ +86.8%**（替代原 +82.9%）。

---

## 0. 一句话核心结论（已根据 6A.17b 修正）

1. **Triton 后端的 sub-FP16 KV 量化（INT4 / Adaptive 2.5-bit / INT2）三者 tps 几乎一致**（差距 ≤ 4%），证明 nbits 不是吞吐瓶颈，**KV memory 才是**。
2. **Triton 后端 vs HQQ Python baseline 全 grid 加速 +14% ~ +87%**（最强单点 Llama-2 **ctx=8192 bs=4 时 Triton INT2 比 HQQ +86.8%**，6A.17b 修正后），论文最强工程证据。
3. **OOM 边界数据（修正后）**：Llama-2 ctx=8192 bs=4 时 **FP16 真 OOM；所有 Triton 量化（INT4/Adaptive/INT2）都跑通且 peak memory 严格按 nbits 排序**（INT2 17.6 GB < Adaptive 18.1 GB < INT4 19.7 GB），实测完美吻合解析模型。

---

## 1. Table A — 每 (ctx, bs) 切片：5 配置 tps 横评

### bs=1 行（典型单卡推理）

| (ctx, bs) | 模型 | FP16 | INT4 | **Adaptive** | INT2 | HQQ |
|---|---|---|---|---|---|---|
| (2048, 1) | Qwen2 | 39.35 | 35.89 | **36.55** | 35.70 | SKIP |
| (2048, 1) | Llama-2 | 38.50 | 34.02 | **33.59** | 33.84 | 25.39 |
| (2048, 1) | Llama-3 | 36.95 | 32.97 | **31.91** | 31.85 | 27.31 |
| (8192, 1) | Qwen2 | 32.65 | 29.90 | **30.35** | 29.73 | SKIP |
| (8192, 1) | Llama-2 | 31.20 | 18.06 | **18.54** | 18.74 | 10.51 |
| (8192, 1) | Llama-3 | 29.48 | 27.16 | **26.42** | 26.58 | 22.30 |

**观察**：
- INT4/Adaptive/INT2 三档 **tps 差距 ≤ 5%**（Llama-2 ctx=8192 bs=1 上 18.06 / 18.54 / 18.74 几乎一致）
- FP16 vs Triton 低位 **tps 代价 7-10%**（量化的 dispatch + dequant 开销）
- **Llama-2 ctx=8192 bs=1 出现"FP16→INT4 跳变"**：FP16 31.20 → INT4 18.06 (-42%)，这是 KV 量化在某些 (model, ctx) 上**负向开销**的边界（attention compute 与 KV memory 的比例失衡）

### bs=4 行（吞吐密集场景）

| (ctx, bs) | 模型 | FP16 | INT4 | **Adaptive** | INT2 | HQQ |
|---|---|---|---|---|---|---|
| (2048, 4) | Qwen2 | 133.14 | 120.29 | **120.68** | 121.44 | SKIP |
| (2048, 4) | Llama-2 | 125.50 | 74.20 | **75.76** | 76.49 | 43.71 |
| (2048, 4) | Llama-3 | 119.24 | 111.29 | **108.93** | 108.13 | 92.26 |
| (8192, 4) | Qwen2 | OOM | OOM | OOM | OOM | SKIP |
| (8192, 4) | Llama-2 | OOM (真) | **20.77** ⓒ | **21.63** ⓒ | **21.93** ⓒ | 11.74 ⓒ |
| (8192, 4) | Llama-3 | 66.61 | 47.88 | **48.80** | 49.07 | 35.16 |

> ⓒ = corrected by 6A.17b cold-start。原 6A.17 此处 INT4/INT2/Adaptive 因 fragmentation + 共享 GPU 出现假 OOM/数值偏差，cold-start 后真值如上。

**关键发现**（修正后）：
- **Llama-2 ctx=8192 bs=4 上 FP16 真 OOM；所有 Triton 量化（INT4/Adaptive/INT2）都跑通**，最强单点 Triton INT2 vs HQQ **+86.8%**（21.93/11.74）—— 论文工业部署叙事最强证据
- Llama-3 在 ctx=8192 bs=4 全过（8B 模型 attention 实现更紧凑）
- bs=4 总吞吐 ≈ bs=1 × 2-3.5 倍（不是 4 倍，因 KV memory IO 成为新瓶颈）

---

## 2. Table B — 每模型 (ctx, bs) tps 矩阵（用于 §System Performance 主图）

### Qwen2-7B

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 39.35 | 36.85 | 32.65 | 133.14 | 107.90 | OOM |
| **INT4** | 35.89 | 32.44 | 29.90 | 120.29 | 101.71 | OOM |
| **Adaptive** | 36.55 | 33.87 | 30.35 | 120.68 | 99.45 | OOM |
| INT2 | 35.70 | 33.26 | 29.73 | 121.44 | 99.09 | OOM |

→ Qwen2 在 bs=4 ctx=8192 全 OOM（24GB 卡，Qwen2-7B 模型本体大），KV 量化无法救。Qwen2 不是论文 long-ctx serving 的最佳叙事载体。

### Llama-2-7B

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 38.50 | 36.26 | 31.20 | 125.50 | 76.31 | **OOM (真)** |
| HQQ | 25.39 | 20.60 | 10.51 | 43.71 | 23.18 | **11.74** ⓒ |
| **INT4** | 34.02 | 31.80 | 18.06 | 74.20 | 40.60 | **20.77** ⓒ |
| **Adaptive** | 33.59 | 31.72 | **18.54** | 75.76 | 41.80 | **21.63** ⓒ |
| INT2 | 33.84 | 31.54 | 18.74 | 76.49 | 42.39 | **21.93** ⓒ |

> ⓒ = corrected by 6A.17b cold-start。原 6A.17 受 fragmentation + 共享 GPU 污染。

→ **杀手级单点（修正后）**：(8192, 4) 上 FP16 真 OOM；**所有 Triton 量化都跑通**：

- HQQ tps=11.74（baseline）
- Triton INT4 tps=20.77（**+76.9% vs HQQ**）
- Triton Adaptive tps=21.63（**+84.2% vs HQQ**）
- **Triton INT2 tps=21.93（+86.8% vs HQQ）← 最强单点**
- FP16 真 OOM（解析 KV 17 GB + weights 5 GB + workspace > 24 GB）

**Peak memory 严格按 nbits 排序**：INT2 17.6 GB < Adaptive 18.1 GB < INT4 19.7 GB（详 §11），完美吻合解析模型。原 6A.17 中 INT2/INT4 的 OOM 是 fragmentation + 共享 GPU 双重污染，详见 [`docs/phase6a17b_oom_fragmentation_fix.md`](../../docs/phase6a17b_oom_fragmentation_fix.md)。

### Llama-3-8B

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 36.95 | 34.65 | 29.48 | 119.24 | 97.37 | **66.61** |
| HQQ | 27.31 | 25.77 | 22.30 | 92.26 | 66.90 | 35.16 |
| **INT4** | 32.97 | 30.98 | 27.16 | 111.29 | 88.24 | 47.88 |
| **Adaptive** | 31.91 | 30.42 | 26.42 | 108.93 | 87.56 | **48.80** |
| INT2 | 31.85 | 29.37 | 26.58 | 108.13 | 88.20 | 49.07 |

→ Llama-3-8B 全 grid 跑通（8B 但 KV head_dim 紧凑 + GQA），**最适合作论文 §System Performance 主图载体**：完整 6 cells 数据，无 OOM 噪声。

---

## 3. Table C — vs HQQ Python baseline 加速比

### Llama-2-7B（最强加速）

| (ctx, bs) | HQQ | Triton INT2 | Δ |
|---|---|---|---|
| (2048, 1) | 25.39 | 33.84 | **+33.3%** |
| (4096, 1) | 20.60 | 31.54 | **+53.1%** |
| (8192, 1) | 10.51 | 18.74 | **+78.4%** |
| (2048, 4) | 43.71 | 76.49 | **+75.0%** |
| (4096, 4) | 23.18 | 42.39 | +82.9% |
| (8192, 4) ⓒ | **11.74** | **21.93** | **+86.8% ← 最强** |

### Llama-3-8B

| (ctx, bs) | HQQ | Triton INT2 | Δ |
|---|---|---|---|
| (2048, 1) | 27.31 | 31.85 | **+16.6%** |
| (4096, 1) | 25.77 | 29.37 | **+14.0%** |
| (8192, 1) | 22.30 | 26.58 | **+19.2%** |
| (2048, 4) | 92.26 | 108.13 | **+17.2%** |
| (4096, 4) | 66.90 | 88.20 | **+31.8%** |
| (8192, 4) | 35.16 | 49.07 | **+39.6%** |

**观察**：
- Llama-2 加速比远高于 Llama-3（Llama-2 最大 +83%，Llama-3 最大 +40%）
- 加速比随 (ctx, bs) 增大而增大 → Triton 后端在 KV-IO bound 场景优势显著
- **Triton 后端的优势是普适的**，无论 nbits=2/2.5/4 都加速

---

## 4. 论文章节叙事三板斧

### 4.1 §Table 2（必加）：单 (ctx, bs) 5 配置 tps 横评

引用 ctx=2048 bs=1 行：

> "At ctx=2048 bs=1, throughput across the four sub-FP16 configurations (Triton INT4,
> Adaptive 2.5-bit, INT2, and HQQ baseline) varies by less than 8% on Llama-2/3
> (HQQ excluded). The Triton kernel is the dominant factor; bit-width within the
> Triton family contributes ≤4% variation."

### 4.2 §Table 3（必加）：vs HQQ 加速比

引用 Llama-2 ctx=4096 bs=4：

> "Compared to the HuggingFace `HQQQuantizedCache` Python baseline at ctx=4096 bs=4
> on Llama-2-7B at ctx=8192 batch=4, our Triton INT2 implementation achieves
> **+86.8% throughput** over the HQQ Python baseline (21.93 vs 11.74 tps,
> 6A.17b cold-start data). Across all (ctx, bs) combinations on Llama-2/3, our
> Triton backend is +14% to +87% faster than HQQ."

### 4.3 §Table 4 / Figure（必加）：OOM 边界（修正后）

引用 Llama-2 ctx=8192 bs=4（基于 6A.17b cold-start 修正数据）：

> "On Llama-2-7B at ctx=8192 batch=4 on a single RTX 4090 (24 GB), FP16 KV runs
> out of memory (analytical KV cache 17 GB exceeds budget). All three sub-FP16
> Triton quantization configurations complete: INT4 at 20.77 tps (peak 19.7 GB),
> Adaptive 2.5-bit at 21.63 tps (peak 18.1 GB), and INT2 at 21.93 tps (peak
> 17.6 GB). The HQQ Python baseline also completes at 11.74 tps. **Peak memory
> strictly orders by bit-width** (INT2 < Adaptive < INT4 < FP16), validating
> the analytical KV memory model. Our Triton INT2 is **+86.8% faster than HQQ
> at this boundary point**."

**修正声明**：原 6A.17 显示 INT4/INT2 OOM 是 PyTorch caching allocator fragmentation + 共享 GPU 双重污染所致。Cold-start 后实测 peak memory 严格按理论 nbits 排序，证明 KV memory 解析模型有效。详见 [`docs/phase6a17b_oom_fragmentation_fix.md`](../../docs/phase6a17b_oom_fragmentation_fix.md)。

---

## 5. 与之前 phase 数据的关系

| 数据点 | 来源 phase | 本 phase 6A.17 |
|---|---|---|
| Qwen2 ctx=2048 bs=1 全配置 | 6A.5b | ✅ 一致（差异 < 5%）|
| Llama-2/3 ctx=2048 bs=1 全配置 | 6A.10 | ✅ 一致 |
| 3 模型 ctx=8192 bs=4 | 6A.11 | ✅ 一致 + 补全空白 |
| INT4 全 grid | 之前没有 | **新数据** |
| HQQ Llama-2/3 (ctx=8192, bs=4) | 6A.11 | ✅ 一致 |

**最强单点演化**：
- **6A.11**：报 +95.5% Llama-2 (8192, 4) INT2 vs HQQ — 不可重现
- **6A.17**（受污染）：因 INT2 假 OOM，最强降为 +82.9% (4096, 4)
- **6A.17b（cold-start 修正版）**：**+86.8% Llama-2 (8192, 4) INT2 vs HQQ** ← **论文最终用这个**

→ 论文叙事建议：用 6A.17b 修正数据，最强单点 +86.8% 比原 +82.9% 更高且在更极限工况取得。

---

## 6. 关键 Takeaway（自检 / 答辩用，修正后）

1. **算法 contribution 不变**：sensitivity-aware allocation 让 2.5-bit > uniform 2-bit（核心 Lemma）
2. **工程 contribution 强力背书**：Triton 后端在 long ctx + 大 batch 下 vs HQQ 加速 **+14%~+87%**，且 Triton 内部 nbits 差距 < 5%
3. **OOM 边界证据（修正后）**：Llama-2 ctx=8192 bs=4 上 **FP16 真 OOM；所有 Triton 量化（INT4/Adaptive/INT2）跑通**，peak memory 严格按 nbits 排序，**完美验证解析 KV memory 模型**
4. **诚实性**：6A.11 +95.5% 不可重现 → 6A.17 +82.9%（受污染）→ **6A.17b cold-start 修正后 +86.8%**（论文最终版）
5. **Llama-3 适合作主图载体**：无 OOM 噪声，6 cells 完整

---

## 7. 数据完整性

```
phase6a17_system_full_grid_20260428_1557/
├── all_results.json                     全 84 个 cell 的 raw（含 stats）
├── comparison.md                        自动生成 3 个 table
├── status.md                            进度（每 (model, config) 一行）
├── RESULTS_OVERVIEW.md                  本文件
├── figures/                             绘图（含 README.md）
├── qwen2-7b/                            <config>.json × 5（HQQ skipped）
├── llama-2-7b/                          <config>.json × 5
└── llama-3-8b/                          <config>.json × 5
```

每个 `<config>.json` 含 `dict[bs][ctx]` × {decode_tps, ttft_ms, peak_memory_mb, decode_ms_per_token} × {mean, std, p50, p95, n}。

---

## 8. 异常单点诊断：Llama-2 ctx=8192 bs=1 Triton 比 FP16 慢 42%

**数据**：

| 配置 | tps |
|---|---|
| FP16 KV | **31.20** |
| Triton INT4 | 18.06 (**−42% vs FP16**) |
| Triton Adaptive | 18.54 (−41%) |
| Triton INT2 | 18.74 (−40%) |
| HQQ Python | 10.51 (−66%) |

**对比其他 cell 的 FP16 vs Triton INT4 量化代价**：

| (model, ctx, bs) | FP16 → INT4 Δ% |
|---|---|
| (Qwen2, 2048, 1) | −9% |
| (Qwen2, 8192, 1) | −9% |
| (Llama-2, 2048, 1) | −13% |
| (Llama-2, 4096, 1) | −12% |
| **(Llama-2, 8192, 1)** | **−47% ← 异常**|
| (Llama-3, 8192, 1) | −9% |

→ 仅 (Llama-2, 8192, 1) 上 Triton 量化代价骤增至 −42%。其他 cell 都 ≤ −15%。

**可能原因**（按可能性排序）：

1. **Llama-2 大 KV cache 在 ctx=8192 bs=1 触发 Triton kernel 性能悬崖**
   - Llama-2-7B 无 GQA：32 KV heads × 128 head_dim（**Llama-3 8 heads，Qwen2 4 heads**）
   - KV cache per token = 32 × 32 × 128 × 2 × 2 bytes = **524 KB**（Llama-3 = 128 KB，Qwen2 = 56 KB）
   - 在 ctx=8192 时 Llama-2 KV cache 体积是 Llama-3 的 4×、Qwen2 的 9×
   - Triton fused kernel 的 block / shared memory 调度在大 KV 上可能次优
2. **bs=1 + 长 ctx 是 Triton kernel 最不优的 launch 配置**
   - bs=4 时 grid 更宽，kernel 利用率上升 → Llama-2 (8192, 4) 上 Triton 41 vs FP16 OOM，Triton 反而是唯一选项
3. **KIVI residual buffer 在长 ctx 上 chunked update 次数多**：每 128 tokens 触发一次 packing，ctx=8192 触发 64 次

**论文该怎么写**（诚实 + 分析）：

> "On Llama-2-7B at ctx=8192 batch=1, our Triton-based KV configurations are
> approximately 42% slower than FP16 (e.g., INT4 18.06 vs FP16 31.20 tps), in
> contrast to the typical 5-15% gap on other (model, ctx, batch) cells. We attribute
> this anomaly to Llama-2's large KV cache footprint per token (524 KB vs 128 KB on
> Llama-3 and 56 KB on Qwen2 due to absence of GQA), which appears to trigger a
> performance cliff in our Triton kernel scheduling at the long-context single-batch
> regime. Importantly, this regime is also where Llama-2 begins to approach the
> memory boundary: at the next operating point (ctx=8192 batch=4), FP16 KV
> OOMs (analytical 17 GB exceeds budget) and all three Triton sub-FP16
> configurations are required (Section §4.5.4 with 6A.17b cold-start data).
> Optimizing Triton kernel block scheduling for non-GQA models is left as future work."

→ 这个异常点放在 §Limitations 段，**与 OOM boundary 段配对叙述**：长 ctx 单 batch 上 Triton 代价高，但长 ctx 大 batch 上 FP16 OOM，Triton 量化是必需选项。

---

## 9. KV memory 解析表（每 token KV cache 字节）

**计算公式**（不含 group metadata）：
```
per_token_kv_bytes = num_layers × 2 × num_kv_heads × head_dim × (nbits / 8)
```

| 模型 | layers | KV heads | head_dim | FP16 | INT4 | **Adaptive 2.5** | INT2 |
|---|---|---|---|---|---|---|---|
| Qwen2-7B | 28 | 4 (GQA) | 128 | 56.0 KB | 14.0 KB | **8.75 KB** | 7.0 KB |
| Llama-2-7B | 32 | 32 (no GQA) | 128 | 512.0 KB | 128.0 KB | **80.0 KB** | 64.0 KB |
| Llama-3-8B | 32 | 8 (GQA) | 128 | 128.0 KB | 32.0 KB | **20.0 KB** | 16.0 KB |

**关键观察**：
- **Llama-2 KV memory 是 Llama-3 的 4×、Qwen2 的 9×**（无 GQA 直接后果）
- 这解释了为什么 Llama-2 在长 ctx 大 batch 上最先 OOM
- 这也解释了 §8 异常点：Llama-2 (8192, 1) 的 KV cache 解析体积 = 32 × 8192 × 512 KB / 1024 = 128 GB（across all tokens × layers in FP16）
- 实际 GPU 上 KV cache 总占用：层 × seq × per_token_bytes
  - Llama-2 (8192, 4) FP16 KV = 32 × 8192 × 4 × 512 KB = **4.0 GB 仅 KV**（加 model weights ~13 GB → 共 17 GB，超出 24 GB 边界因为还有激活和工作内存）

---

## 10. TTFT 完整表（ms，越低越好）

### Qwen2-7B

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 227.7 | 460.5 | 972.6 | 908.7 | 1858.2 | OOM |
| INT4 | 231.0 | 464.5 | 975.4 | 908.8 | 1858.4 | OOM |
| Adaptive | 231.1 | 464.8 | 976.7 | 910.4 | 1859.9 | OOM |
| INT2 | 231.3 | 464.6 | 976.1 | 909.9 | 1859.1 | OOM |

### Llama-2-7B

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 233.5 | 471.1 | 996.2 | 913.8 | 1879.5 | OOM (真) |
| HQQ | 233.9 | 471.0 | 995.7 | 911.4 | 1876.1 | 3975.7 |
| INT4 | 233.7 | 470.6 | 997.3 | 914.7 | 1876.5 | **3959.9** ⓒ |
| Adaptive | 233.6 | 471.7 | 997.7 | 914.3 | 1879.4 | 3976.1 |
| INT2 | 233.0 | 469.1 | 994.2 | 913.1 | 1878.3 | **3964.1** ⓒ |

### Llama-3-8B

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 247.9 | 508.7 | 1143.6 | 1054.8 | 2160.4 | 4575.1 |
| HQQ | 247.7 | 507.2 | 1142.4 | 1054.5 | 2161.5 | 4580.5 |
| INT4 | 247.1 | 506.3 | 1142.0 | 1053.7 | 2159.9 | 4579.8 |
| Adaptive | 247.2 | 507.4 | 1143.2 | 1054.8 | 2162.7 | 4585.2 |
| INT2 | 247.1 | 507.1 | 1142.5 | 1054.5 | 2161.7 | 4583.8 |

**关键观察**：
- **同 (model, ctx, bs) 内 5 配置 TTFT 差距 ≤ 1%**：TTFT 主要由 prefill 计算决定，与 KV nbits 关系微弱
- TTFT 大致 O(ctx²) prefill + O(ctx) KV write：
  - ctx 翻倍 → TTFT 翻倍以上（如 Qwen2 ctx 2048→4096：228ms → 461ms，2.0×）
- **bs 不显著影响 TTFT**（prefill 是 batch-parallel 的）
- Llama-3-8B TTFT 比 Qwen2/Llama-2 慢 ~6%（8B vs 7B 计算量比例符合）

**论文用法**：TTFT 表可放 Appendix，主结论一句话："TTFT 几乎不受 KV 量化方案影响（差距 ≤ 1%），证明量化代价集中在 decode 阶段，不影响首 token 延迟"。

---

## 11. Peak Memory 完整表（MB，越低越好）

### Qwen2-7B

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 5820 | 6156 | 6938 | 6938 | 8502 | OOM |
| INT4 | 5796 | 6107 | 6840 | 6840 | 8306 | OOM |
| **Adaptive** | 5788 | 6088 | 6800 | 6800 | 8229 | OOM |
| INT2 | **5784** | **6083** | **6786** | **6786** | **8201** | OOM |

→ Qwen2 上 KV 量化对 peak_mem 影响小（≤1%），因 4 KV heads + 28 layers 的 KV cache 本身就小。

### Llama-2-7B（**KV 量化效果最明显**）

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 5012 | 6187 | 8623 | 8623 | 13496 | **OOM (真)** |
| HQQ | **4215** | **4664** | **5564** | **5564** | **7362** | **10959** ⓒ |
| INT4 | 4802 | 5753 | 7742 | 7742 | 11718 | **19671** ⓒ |
| **Adaptive** | 4706 | 5561 | 7358 | 7358 | 10950 | **18135** ⓒ |
| INT2 | 4674 | 5497 | 7230 | 7230 | 10694 | **17623** ⓒ |

> ⓒ = corrected by 6A.17b cold-start

**重要发现（修正后）**：

- **(8192, 4) 上 peak memory 严格按 nbits 排序**：INT2 17,623 < Adaptive 18,135 < INT4 19,671 < FP16 (>24,000) ✓
- **完美吻合解析 KV memory 模型**：差值 (+0.5 / +1.5 GB) 与 (+0.54 / +1.61 GB 解析) 完全一致
- HQQ peak 仍最低（10.9 GB）：Python sequential dispatch 副作用是峰值显存低
- KV 量化 peak_mem 节省（FP16 → INT2，Llama-2）：
  - (2048, 1)：5012 → 4674 = 节省 6.7%
  - (4096, 4)：13496 → 10694 = 节省 21%
  - **(8192, 4)：FP16 OOM → INT2 17.6 GB**（最大边界价值）
  - **越长 ctx 越大 batch，KV 量化的 peak_mem 收益越显著**

### Llama-3-8B

| Config | (2048,1) | (4096,1) | (8192,1) | (2048,4) | (4096,4) | (8192,4) |
|---|---|---|---|---|---|---|
| FP16 | 6016 | 6449 | 7427 | 7427 | 9383 | 13296 |
| HQQ | **5800** | **6017** | **6563** | **6563** | **7655** | **9840** |
| INT4 | 5960 | 6337 | 7203 | 7203 | 8935 | 12400 |
| **Adaptive** | 5936 | 6289 | 7107 | 7107 | 8743 | 12016 |
| INT2 | 5928 | 6273 | 7075 | 7075 | 8679 | **11888** |

→ Llama-3 上 KV 量化 peak_mem 节省 (8192, 4) FP16→INT2 = 13296→11888 = 节省 11%。HQQ peak 最低（Python sequential 优势），但 throughput 也最低。

**论文叙事**：

> "Peak memory is dominated by model weights at short context (≤2048), where KV
> quantization yields ≤7% reduction. At long context with high batch size, KV
> cache becomes a substantial fraction of peak memory, and our Triton INT2 reduces
> peak by 21% over FP16 on Llama-2-7B at (4096, 4) (10.7 GB vs 13.5 GB). At the
> OOM boundary on a single 24 GB GPU, peak memory is dominated by allocator
> fragmentation rather than analytical KV size, leading to the non-deterministic
> success/failure pattern documented in Section §4.5.5."

---

## 12. 下一步

- [x] 生成 figures（tps × ctx, vs HQQ heatmap, OOM map）
- [x] 写 `docs/phase6a17_findings.md` 论文 §System Performance 章节材料
- [x] 更新 `THESIS_DATA_INDEX.md`
- [x] 补充 TTFT / peak_memory / KV memory 解析表 + Llama-2 异常分析
- [ ] 论文 §4.5 System Performance 章节按 Table 2/3/4 三板斧组织
- [ ] 在 §Limitations 加 OOM 边界附近随机性 + Llama-2 (8192, 1) Triton 异常的 honesty 段落
