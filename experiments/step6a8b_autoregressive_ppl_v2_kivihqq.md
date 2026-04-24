# `experiments/step6a8b_autoregressive_ppl_v2_kivihqq.py` 模块说明

## 作用

Phase 6A.8 的修订版，加入 KIVI-canonical axis HQQ baseline 修复 PPL=2074 配置错误。

## 与 6A.8 的差异

| 维度 | 6A.8 | 6A.8b |
|---|---|---|
| HQQ baseline | 1 个（axis=0，PPL=2074 崩溃）| **2 个（axis=0 旧 + axis_key=-2 KIVI）**|
| Fused 配置 | v2 patch（同）| 同（v2 patch）|
| 评估协议 | 自回归 PPL with KV cache | 完全一致 |
| baseline 用于相对差 | axis=0 HQQ | **HQQ KIVI（公平 baseline）**|
| 输出目录 | `phase6a8_autoregressive_ppl_v2_*` | **`phase6a8b_autoregressive_ppl_v2_kivihqq_*`** |

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | `models/qwen2-7b-awq` | |
| `--precision_map_file` | （必填）| Phase 5A 产物 |
| `--n_samples` | 20 | wikitext-2 chunk 数 |
| `--prefix_len` | 1024 | prefill 长度 |
| `--eval_len` | 128 | 评分长度 |
| `--quick` | False | n=3, eval_len=64 |

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 5 个配置

1. `awq_fp16kv` — DynamicCache（无 KV 量化）
2. `awq_hqq_kv2_axis0` — HQQ INT2，axis_key=0/0（旧错配置）
3. `awq_hqq_kv2_kivi` — HQQ INT2，axis_key=-2 / axis_value=-1（KIVI 标准）
4. `awq_fused_int2_v2` — v2 KIVIStyleQuantizedKVCache (INT2)
5. `awq_fused_adaptive_v2` — v2 Adaptive (2.5-bit)

## 输出

`results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_<YYYYMMDD_HHMM>/`：

| 文件 | 内容 |
|---|---|
| `comparison.md` | 5 配置 PPL 对比 + 相对 KIVI HQQ / FP16 / Fused INT2 v2 的差距 |
| `ppl_results.json` | 全部数值（PPL / NLL / per-sample PPL / 耗时）|
| `RESULTS_README.md` | 结果说明（自动生成 + 运行后增补）|

## 与其他模块依赖

- `eval/autoregressive_ppl.py` — 核心 PPL 计算
- `quantization/kivi/cache.py` — `build_kv_quant_cache` 接 HQQ
- `quantization/kivi/fused_attention_v2.py` — v2 cache 类
