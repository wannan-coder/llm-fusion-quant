# Phase 6A.17 系统侧完整 grid 对比

> 生成时间：2026-04-28 17:12
> Grid：3 模型 × 5 配置 × 3 ctx × 2 bs
> 协议：force_min_new_tokens=True, n_runs=5, gen_length=128

---

## Table A — 每 (ctx, bs) 切片：5 配置 × 3 模型 decode tps

### bs=1, ctx=2048

| 模型 | FP16 KV (DynamicCache) | HQQ Python INT2 (axis=0) | Triton INT4 v2 (new) | Triton Adaptive 2.5-bit v2 (ours) | Triton INT2 v2 |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | 39.35 | SKIP | 35.89 | 36.55 | 35.70 |
| Llama-2-7B | 38.50 | 25.39 | 34.02 | 33.59 | 33.84 |
| Llama-3-8B | 36.95 | 27.31 | 32.97 | 31.91 | 31.85 |

### bs=1, ctx=4096

| 模型 | FP16 KV (DynamicCache) | HQQ Python INT2 (axis=0) | Triton INT4 v2 (new) | Triton Adaptive 2.5-bit v2 (ours) | Triton INT2 v2 |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | 36.85 | SKIP | 32.44 | 33.87 | 33.26 |
| Llama-2-7B | 36.26 | 20.60 | 31.80 | 31.72 | 31.54 |
| Llama-3-8B | 34.65 | 25.77 | 30.98 | 30.42 | 29.37 |

### bs=1, ctx=8192

| 模型 | FP16 KV (DynamicCache) | HQQ Python INT2 (axis=0) | Triton INT4 v2 (new) | Triton Adaptive 2.5-bit v2 (ours) | Triton INT2 v2 |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | 32.65 | SKIP | 29.90 | 30.35 | 29.73 |
| Llama-2-7B | 31.20 | 10.51 | 18.06 | 18.54 | 18.74 |
| Llama-3-8B | 29.48 | 22.30 | 27.16 | 26.42 | 26.58 |

### bs=4, ctx=2048

| 模型 | FP16 KV (DynamicCache) | HQQ Python INT2 (axis=0) | Triton INT4 v2 (new) | Triton Adaptive 2.5-bit v2 (ours) | Triton INT2 v2 |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | 133.14 | SKIP | 120.29 | 120.68 | 121.44 |
| Llama-2-7B | 125.50 | 43.71 | 74.20 | 75.76 | 76.49 |
| Llama-3-8B | 119.24 | 92.26 | 111.29 | 108.93 | 108.13 |

### bs=4, ctx=4096

| 模型 | FP16 KV (DynamicCache) | HQQ Python INT2 (axis=0) | Triton INT4 v2 (new) | Triton Adaptive 2.5-bit v2 (ours) | Triton INT2 v2 |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | 107.90 | SKIP | 101.71 | 99.45 | 99.09 |
| Llama-2-7B | 76.31 | 23.18 | 40.60 | 41.80 | 42.39 |
| Llama-3-8B | 97.37 | 66.90 | 88.24 | 87.56 | 88.20 |

### bs=4, ctx=8192

| 模型 | FP16 KV (DynamicCache) | HQQ Python INT2 (axis=0) | Triton INT4 v2 (new) | Triton Adaptive 2.5-bit v2 (ours) | Triton INT2 v2 |
| --- | --- | --- | --- | --- | --- |
| Qwen2-7B | — | SKIP | — | — | — |
| Llama-2-7B | — | 11.79 | — | 21.57 | — |
| Llama-3-8B | 66.61 | 35.16 | 47.88 | 48.80 | 49.07 |

---

## Table B — 每模型 tps × (ctx, bs) 矩阵

### Qwen2-7B

| Config | ctx=2048|bs=1 | ctx=4096|bs=1 | ctx=8192|bs=1 | ctx=2048|bs=4 | ctx=4096|bs=4 | ctx=8192|bs=4 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 KV (DynamicCache) | 39.35 | 36.85 | 32.65 | 133.14 | 107.90 | — |
| HQQ Python INT2 (axis=0) | — | — | — | — | — | — |
| Triton INT4 v2 (new) | 35.89 | 32.44 | 29.90 | 120.29 | 101.71 | — |
| Triton Adaptive 2.5-bit v2 (ours) | 36.55 | 33.87 | 30.35 | 120.68 | 99.45 | — |
| Triton INT2 v2 | 35.70 | 33.26 | 29.73 | 121.44 | 99.09 | — |

### Llama-2-7B

| Config | ctx=2048|bs=1 | ctx=4096|bs=1 | ctx=8192|bs=1 | ctx=2048|bs=4 | ctx=4096|bs=4 | ctx=8192|bs=4 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 KV (DynamicCache) | 38.50 | 36.26 | 31.20 | 125.50 | 76.31 | — |
| HQQ Python INT2 (axis=0) | 25.39 | 20.60 | 10.51 | 43.71 | 23.18 | 11.79 |
| Triton INT4 v2 (new) | 34.02 | 31.80 | 18.06 | 74.20 | 40.60 | — |
| Triton Adaptive 2.5-bit v2 (ours) | 33.59 | 31.72 | 18.54 | 75.76 | 41.80 | 21.57 |
| Triton INT2 v2 | 33.84 | 31.54 | 18.74 | 76.49 | 42.39 | — |

### Llama-3-8B

| Config | ctx=2048|bs=1 | ctx=4096|bs=1 | ctx=8192|bs=1 | ctx=2048|bs=4 | ctx=4096|bs=4 | ctx=8192|bs=4 |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 KV (DynamicCache) | 36.95 | 34.65 | 29.48 | 119.24 | 97.37 | 66.61 |
| HQQ Python INT2 (axis=0) | 27.31 | 25.77 | 22.30 | 92.26 | 66.90 | 35.16 |
| Triton INT4 v2 (new) | 32.97 | 30.98 | 27.16 | 111.29 | 88.24 | 47.88 |
| Triton Adaptive 2.5-bit v2 (ours) | 31.91 | 30.42 | 26.42 | 108.93 | 87.56 | 48.80 |
| Triton INT2 v2 | 31.85 | 29.37 | 26.58 | 108.13 | 88.20 | 49.07 |

---

## Table C — vs HQQ Python baseline tps 加速比（Llama-2/3）

| 模型 | (ctx, bs) | HQQ Python | Triton INT4 | Triton Adaptive | Triton INT2 | INT2 vs HQQ |
| --- | --- | --- | --- | --- | --- | --- |
| Llama-2-7B | (2048, 1) | 25.39 | 34.02 | 33.59 | 33.84 | +33.3% |
| Llama-2-7B | (4096, 1) | 20.60 | 31.80 | 31.72 | 31.54 | +53.1% |
| Llama-2-7B | (8192, 1) | 10.51 | 18.06 | 18.54 | 18.74 | +78.4% |
| Llama-2-7B | (2048, 4) | 43.71 | 74.20 | 75.76 | 76.49 | +75.0% |
| Llama-2-7B | (4096, 4) | 23.18 | 40.60 | 41.80 | 42.39 | +82.9% |
| Llama-2-7B | (8192, 4) | 11.79 | — | 21.57 | — | — |

| Llama-3-8B | (2048, 1) | 27.31 | 32.97 | 31.91 | 31.85 | +16.6% |
| Llama-3-8B | (4096, 1) | 25.77 | 30.98 | 30.42 | 29.37 | +14.0% |
| Llama-3-8B | (8192, 1) | 22.30 | 27.16 | 26.42 | 26.58 | +19.2% |
| Llama-3-8B | (2048, 4) | 92.26 | 111.29 | 108.93 | 108.13 | +17.2% |
| Llama-3-8B | (4096, 4) | 66.90 | 88.24 | 87.56 | 88.20 | +31.8% |
| Llama-3-8B | (8192, 4) | 35.16 | 47.88 | 48.80 | 49.07 | +39.6% |

---

## 解读建议

- **Table A**：固定 (ctx, bs) 后看 5 配置 tps —— sub-FP16 量化方案 tps 应基本持平
- **Table B**：固定模型后看 (ctx, bs) 扩张 —— 长 ctx + 大 bs 时低 nbits 的内存优势浮现（可能体现为 OOM/不 OOM）
- **Table C**：vs HQQ 加速比 —— Triton 后端比 Python HQQ 显著 +%（论文最强单点 +95.5%）

详见 `RESULTS_OVERVIEW.md` 综合解读。

