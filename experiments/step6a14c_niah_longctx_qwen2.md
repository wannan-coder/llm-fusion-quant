# `experiments/step6a14c_niah_longctx_qwen2.py` 模块说明

## 作用

Phase 6A.14c：Qwen2-7B 长 ctx NIAH 扩展（16K + 32K）。
6A.14 主 NIAH 在 ctx ≤ 8K 上看到三配置都 ≥95% 区分度低，本脚本扩到长 ctx
让 Adaptive 优势在 KV 量化误差累积更明显的场景下显现。

**仅 Qwen2-7B**（max_pos=131072 支持），Llama-2/3 物理上做不了（max_pos=4K/8K）。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | `models/qwen2-7b-awq` | AWQ 模型路径 |
| `--pmap` | Phase 5A precision_map | precision map JSON |
| `--ctx_lengths` | `16384,32768` | 长 ctx 列表 |
| `--depths` | `0.1,0.25,0.5,0.75,0.9` | needle 位置百分比 |
| `--out_dir` | （None 时自动按时间戳）| 覆盖输出目录 |

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 输出

`results/phase6a14c_niah_longctx_qwen2_<YYYYMMDD_HHMM>/`：

```
phase6a14c_niah_longctx_qwen2_<ts>/
├── comparison.md                  按 ctx 拆分的对比表 + Adaptive vs INT2 per-cell Δ
├── all_results.json               全部 raw 数据
└── qwen2-7b/
    ├── awq_fp16kv_results.json
    ├── awq_fused_int2_v2_results.json
    └── awq_fused_adaptive_v2_results.json
```

热图与 RESULTS_OVERVIEW.md 由后续 step6a14_niah_plot.py 与 step6a14c_summary.py 生成。

## 协议

- 3 KV 配置（FP16 / Fused INT2 v2 / Fused Adaptive v2）
- 2 ctx × 5 depth × 3 needles = 30 trial per config
- 共 90 trials × 平均 ~45s = 67.5 min

## 与 6A.14 的差异

| 维度 | 6A.14 主 NIAH | 6A.14c（本脚本）|
|---|---|---|
| 模型 | Qwen2-7B + Llama-2-7B + Llama-3-8B | **仅 Qwen2-7B** |
| ctx 范围 | 1024 — 8192 | **16384 — 32768** |
| 目标 | 任务级 sanity check | **找出 INT2 vs Adaptive 显著差距** |
| 预期效果 | 三配置接近 ceiling | **INT2 在长 ctx 下应该掉线更多** |

## 重要预期

按 KV 量化理论：
- 长 ctx → 量化 K/V 占总 cache 比例增大 → 量化误差累积更明显
- INT2 在 ctx=32K 时累积误差比 ctx=8K 更严重
- Adaptive 因 7 层 INT4 救敏感层 → 长 ctx 优势放大
- 预期看到：`accuracy_int2(ctx=32K) < accuracy_int2(ctx=8K)`，
  而 `accuracy_adaptive(ctx=32K) ≈ accuracy_adaptive(ctx=8K)` 接近 1.0

如果**实测仍然 ≥95% 三配置都满分**，说明 Qwen2-7B 在 32K 上 INT2 也够用，
论文叙事只能说"v2 量化在 32K 下仍然安全"。

## 与其他模块依赖

- `eval/needle_in_haystack.py` —— evaluate_niah 函数（无变化复用）
- `quantization/kivi/fused_attention_v2.py` —— v2 cache 类
- HF datasets `wikitext-103-raw-v1` train（已缓存到 `datasets_cache/`）
