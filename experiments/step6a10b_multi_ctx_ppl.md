# `experiments/step6a10b_multi_ctx_ppl.py` 模块说明

## 作用

PLAN_v2 Exp-B 质量侧扩展：6A.8b 只测 prefix=1024 一个点，本脚本扫描多个 ctx 值，
验证 Adaptive 的优势是否在不同上下文长度下都保持。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | （必填）| AWQ 模型路径，e.g. `models/qwen2-7b-awq` |
| `--precision_map_file` | （必填）| Phase 5A 输出的 `precision_map_2p5bit.json` |
| `--out_dir` | （必填）| 输出目录 |
| `--prefix_lens` | `512,1024,2048,4096` | 逗号分隔的 prefix 长度 |
| `--eval_len` | 128 | 逐 token 评分长度 |
| `--n_samples` | 10 | 每个 ctx 的 chunk 数（节省时间默认 10）|
| `--model_label` | qwen2-7b | 报告中显示的模型名 |

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 输出

`<out_dir>/`：
- `ppl_results.json` — `{prefix_len: {config: ppl_dict}}`
- `comparison.md` — PPL 矩阵 + Adaptive vs Fused INT2 v2 关键对比
- `RESULTS_README.md` — 自动生成

## 4 个配置

1. `awq_fp16kv` — DynamicCache 上界
2. `awq_hqq_kv2_axis1` — HQQ 最佳 axis（V-style，同 6A.8b 主对比）
3. `awq_fused_int2_v2` — KIVIStyleQuantizedKVCache (INT2)
4. `awq_fused_adaptive_v2` — AdaptiveKIVIStyleQuantizedKVCache (2.5-bit)

## 与 6A.8b 的关系

6A.8b 是 prefix=1024 一个点；本脚本是多 prefix 扩展。预期 PPL 矩阵和 6A.8b 在
prefix=1024 这一行的数值一致（差异 < 1%，因为 wikitext 取样位置不变）。
