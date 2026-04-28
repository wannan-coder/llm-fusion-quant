# `experiments/step6a16_uniform_int4_baseline.py` 模块说明

## 作用

Phase 6A.16 驱动器：补 Uniform INT4 KV baseline。
**回应论文最致命缺口**："Adaptive 2.5-bit 和 Uniform INT4 怎么比？审稿人必问"。

3 模型 × Uniform INT4（nbits=4）× (autoregressive PPL + system bench)。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--models` | `qwen2-7b,llama-2-7b,llama-3-8b` | 模型列表 |
| `--n_samples` | 20 | PPL chunk 数 |
| `--prefix_len` | 1024 | PPL prefill 长度 |
| `--eval_len` | 128 | PPL 评分长度 |
| `--system_ctx` | 2048 | 系统 bench ctx |
| `--n_runs_system` | 5 | 系统 bench n_runs |
| `--out_dir` | （None 时按时间戳）| 覆盖输出目录 |
| `--skip_system` | False | 跳过系统 bench（仅 PPL）|

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 输出

`results/phase6a16_uniform_int4_baseline_<YYYYMMDD_HHMM>/`：

```
phase6a16_uniform_int4_baseline_<ts>/
├── comparison.md                   主对比表（5 配置 PPL + 系统）
├── all_results.json                全部数据
└── <model_key>/
    ├── ppl_results.json            INT4 PPL（含 per-sample）
    └── system_results.json         INT4 系统数据
```

## 协议

### PPL（与 6A.8b 对齐）

- 自回归 PPL with KV cache：prefix 1024 prefill + 逐 token forward 128 步
- n=20 wikitext-2 chunks
- 每 step attention 用 **uniform INT4** 量化 cache

### 系统 bench（与 6A.5b 对齐）

- ctx=2048, bs=1
- n_warmup=2, n_runs=5
- 强制 min_new_tokens=128（屏蔽 EOS）
- 报告 tps mean ± std + p50/p95 + ms/tok + peak mem

### Uniform INT4 实现

直接复用 v2 KIVI cache，只换 nbits：

```python
KIVIStyleQuantizedKVCache(nbits=4, group_size=64, residual_length=128)
```

**与 Adaptive 2.5-bit 的区别**：所有 28/32 层都用 INT4，没有 per-layer 区分。

## 对比矩阵（comparison.md 自动生成）

5 配置 × 3 模型：
- FP16 KV（来自 6A.8b/6A.10）
- **Uniform INT4 v2（本实验新增）**
- Fused Adaptive 2.5-bit v2（来自 6A.8b/6A.10）
- Fused INT2 v2（来自 6A.8b/6A.10）
- HQQ 在 transformers 上崩，不进对比

关键列：**INT4 vs Adaptive Δ%**（PPL + tps）

## 时间预算

- PPL: 3 模型 × ~1 min = ~5 min
- 系统: 3 模型 × ~5 min = ~15 min
- **总：~20-30 min**

## 论文叙事影响

3 种可能结果：

| 数据形态 | 叙事影响 |
|---|---|
| INT4 PPL ≈ Adaptive PPL（差 < 1%）| ✅ Adaptive 是 Pareto 拐点（存储省 38%，质量几乎相同）|
| INT4 PPL < Adaptive（差 1-5%）| ⚠ Adaptive 是 (memory, quality) trade-off，强调存储省 |
| INT4 PPL << Adaptive（差 > 5%）| ❌ 叙事降级，承认 INT4 是质量优先选项 |

详见运行后的 `RESULTS_OVERVIEW.md` 实测分析。

## 与其他模块依赖

- `eval/autoregressive_ppl.py` — PPL 协议
- `eval/profile_decode_v2.py` — 系统 profiler
- `quantization/kivi/fused_attention_v2.py` — KIVIStyleQuantizedKVCache
- `quantization/kivi/patch.py` — patch_model_for_fused_kv_v2
- 参考数据：`results/phase6a8b_*/` (Qwen2)、`results/phase6a10_*/` (Llama 2/3)
