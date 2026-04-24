# `experiments/step6a5b_singlecard_v2_kivihqq.py` 模块说明

## 作用

Phase 6A.5 的修订版（"v2 系统对照 + KIVI-axis HQQ baseline"）。
6A.5 用 v1 fused kernel（K 量化布局错），论文 Pareto 主图必须用 v2 数据才与 6A.8 自洽；
同时 6A.5/6A.8 用 axis=0 的 HQQ baseline 不公平（KIVI 标准是 axis_key=-2）。
本脚本一次跑 5 个配置，得到所有 baseline 在同一份 v2 实现下的系统数据。

## 与 6A.5 的差异

| 维度 | 6A.5 | 6A.5b |
|---|---|---|
| Fused 配置 | v1 patch（错布局）| **v2 patch（KIVI K-per-channel）**|
| HQQ baseline | 1 个（axis=0）| **2 个（axis=0 旧 + axis_key=-2 KIVI）**|
| 测量协议 | 单卡 / min_new_tokens / n_runs=5 / mean±std | 完全一致 |
| 输出目录 | `phase6a5_singlecard_fixed_*` | **`phase6a5b_singlecard_v2_kivihqq_*`** |

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | `models/qwen2-7b-awq` | AWQ 权重 |
| `--precision_map_file` | （必填）| Phase 5A 输出的 precision_map_2p5bit.json |
| `--ctx_lengths` | `512,2048,4096,8192` | 扫描的 ctx |
| `--gen_length` | 128 | 强制 decode 步数 |
| `--n_warmup` / `--n_runs` | 2 / 5 | |
| `--batch_size` | 1 | |
| `--skip_fp16` / `--skip_hqq_axis0` / `--skip_hqq_kivi` / `--skip_fused_int2` / `--skip_fused_adaptive` | False | 单独跳过某配置 |
| `--dump_generations` | False | dump 首轮生成 |
| `--quick` | False | 冒烟（n_runs=3, ctx=[512,2048]）|

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 5 个配置

1. `awq_fp16kv` — DynamicCache（无 KV 量化）
2. `awq_hqq_kv2_axis0` — HQQ INT2，axis_key=0 / axis_value=0（旧错配置，回归对照）
3. `awq_hqq_kv2_kivi` — HQQ INT2，axis_key=-2 / axis_value=-1（KIVI 论文标准）
4. `awq_fused_int2_v2` — v2 KIVIStyleQuantizedKVCache (INT2)
5. `awq_fused_adaptive_v2` — v2 AdaptiveKIVIStyleQuantizedKVCache (2.5-bit per-layer)

## 输出

`results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_<YYYYMMDD_HHMM>/`：

| 文件 | 内容 |
|---|---|
| `benchmark_<config>.json` | 5 个配置各自的系统指标 |
| `summary.json` | 上述 5 个 JSON 的聚合 |
| `comparison.md` | 自动对比表（含主线 vs HQQ KIVI + 副线 vs HQQ axis=0）|
| `sample_generations.json` | 各配置首轮生成 token id（dump_generations=True）|
| `RESULTS_README.md` | 结果说明（运行后另写）|

## 与其他模块依赖

- `eval/profile_decode_v2.py` — 单卡 profiler（同 6A.5）
- `quantization/kivi/patch.py` — `patch_model_for_kv_quant` (HQQ) + `patch_model_for_fused_kv_v2` / `patch_model_for_adaptive_fused_kv_v2`
- `quantization/kivi/fused_attention_v2.py` — v2 cache 类
