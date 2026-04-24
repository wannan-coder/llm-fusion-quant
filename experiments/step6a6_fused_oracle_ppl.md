# `experiments/step6a6_fused_oracle_ppl.py` 模块说明

## 作用

Phase 6A.6 入口脚本。**闭合 PLAN_v2 主线** —— Phase 6A.5 已经证明
"Fused Adaptive 与 Fused INT2 在系统侧近乎重合"，本阶段补"质量侧"证据：
在与 6A.5 完全一致的 4 配置下，用 oracle PPL 量化生成质量差距。

成功条件：Fused Adaptive 的 oracle PPL 比 Fused INT2 低 ≥25%（PLAN_v2 目标）。

## 输入

通过 CLI：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | `models/qwen2-7b-awq` | AWQ 量化权重路径 |
| `--precision_map_file` | （必填）| Phase 5A 输出的 `precision_map_2p5bit.json` |
| `--n_samples` | 20 | wikitext-2 test 集采样数 |
| `--gen_len` | 128 | 强制 decode 步数（min=max）|
| `--context_lengths` | `2048 8192` | 评测的上下文长度 |
| `--quick` | False | 冒烟模式 (n=3, ctx=[2048])  |

**前置**：`CUDA_VISIBLE_DEVICES=0`（脚本会断言单卡）

## 输出

新建目录 `results/phase6a6_fused_oracle_ppl_qwen2-7b_<YYYYMMDD_HHMM>/`：

| 文件 | 内容 |
|---|---|
| `comparison.md` | 主结果报告，每个 ctx 含 4 配置 PPL + 与 Fused INT2 相对差 + 自动结论 |
| `oracle_scores.json` | 全部数值（mean PPL / per-sample PPL / 耗时）|
| `generations/awq_<config>_ctx<N>.json` | 各配置实际生成的 token id（供事后追溯）|
| `RESULTS_README.md` | 结果文件用途说明（本目录怎么读）|

## 评分约定

- **Generator**：AWQ Qwen2-7B + 4 种 KV cache 配置
  1. `awq_fp16kv` — DynamicCache（无 KV 量化，下界）
  2. `awq_hqq_kv2` — HQQ Python QuantizedCache (INT2)
  3. `awq_fused_int2` — 自研 Triton SimpleQuantizedKVCache (INT2)
  4. `awq_fused_adaptive` — 自研 Triton AdaptiveSimpleQuantizedKVCache (2.5-bit)
- **Oracle**：AWQ Qwen2-7B + DynamicCache（即配置 1 自身）
- 评分 = 对生成序列做 teacher-forcing，取生成部分的 NLL → exp = oracle PPL
- 物理意义：oracle PPL 越低 → 生成 token 越接近 AWQ 权重的"自然分布" → KV 量化噪声越小

**为什么 oracle 用 AWQ 而非 FP16？** 所有 generator 都用 AWQ 权重，差异完全来自 KV
量化策略。用 AWQ 自身做 oracle 可严格隔离"权重量化"与"KV 量化"两个变量，差异可
直接归因于 KV 路径。这与 Phase 5D 约定一致。

## 执行流程（5 次模型加载）

1. 加载 AWQ + 配置 1 (FP16 KV) → 生成 → dump → 释放
2. 加载 AWQ + 配置 2 (HQQ KV2) → 生成 → dump → 释放
3. 加载 AWQ + 配置 3 (Fused INT2) → 生成 → dump → 释放
4. 加载 AWQ + 配置 4 (Fused Adaptive) → 生成 → dump → 释放
5. 加载 AWQ unpatched (oracle) → 对 4 个配置的 dump 做 teacher-forcing 评分

每次加载 ~10s；为何不复用一个加载 → fused 的 monkey-patch 是粘性的，
切换配置必须重启模型避免 patch 状态污染。

## 与其他模块的关系

- 系统侧数据：`results/phase6a5_singlecard_fixed_qwen2-7b_*/`
- 质量侧数据：本目录
- 二者 1:1 配对，构成 PLAN_v2 Exp-A 的 (tps, PPL) Pareto 散点
- `quantization/kivi/patch.py` 提供 patch 函数（同 6A.5）
- `eval/profile_decode_v2.py` 不被本模块直接使用（系统测量与质量评估解耦）
