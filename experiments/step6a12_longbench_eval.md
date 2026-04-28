# `experiments/step6a12_longbench_eval.py` 模块说明

## 作用

LongBench 任务级评测驱动器。3 模型 × 2 任务 × 3 KV 配置 = 18 个 (model, task, config) 组合。
**论文最强质量证据**（PPL 是间接指标，F1 是直接任务级指标）。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--models` | `qwen2-7b,llama-2-7b,llama-3-8b` | 逗号分隔模型名 |
| `--tasks` | `qasper,multifieldqa_en` | 逗号分隔 LongBench 子任务 |
| `--n_samples` | 20 | 每 task 评测样本数 |
| `--out_dir` | （None 时自动按时间戳）| 覆盖输出目录 |

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 模型配置（脚本顶部硬编码）

| 模型 | AWQ 路径 | precision_map | max_input_tokens |
|---|---|---|---|
| Qwen2-7B | `models/qwen2-7b-awq` | Phase 5A 输出 | 6000 |
| Llama-2-7B | `models/llama-2-7b-awq` | overnight orchestrator 输出 | **3500**（4k ctx 限制）|
| Llama-3-8B | `models/llama-3-8b-awq` | overnight orchestrator 输出 | 6000 |

## 输出

`results/phase6a12_longbench_<YYYYMMDD_HHMM>/`：

```
phase6a12_longbench_<ts>/
├── comparison.md                 主结果对比表
├── all_results.json              全部数据
├── RESULTS_README.md             结果说明
└── <model_key>/<task_name>/
    └── <config_key>_results.json  per-config 详细（含 per-sample prediction）
```

## 评测的 3 个 KV 配置

1. **FP16 KV**（DynamicCache 上界参考）
2. **Fused INT2 v2**（KIVI uniform INT2，对照基线）
3. **Fused Adaptive v2**（本文方法）

HQQ baseline 不评测（已知 PPL 崩溃，没必要在 LongBench 上重复证明）。

## 时间预算

- 每 example 推理 ~10–20s（长 ctx + generate 128 tokens）
- 每 (model, task, config) ~5–7 分钟（20 example）
- 18 个组合 × 6 min ≈ **2 小时**

## 与 LongBench 官方评测的差异

- 我们用 LongBench 官方 prompt 模板 + F1 算法（移植 metrics.py）
- 但**只测 3 个配置和 2 个 task**，不是全 21 任务
- n=20 而非全 200 样本（论文实验受时间限制）
- 任务选择标准：QA-style + F1 metric（其他 metric 如 ROUGE 实现复杂，先跳过）

## 与其他模块依赖

- `eval/longbench_eval.py` — 核心 evaluate_longbench 函数
- `quantization/kivi/fused_attention_v2.py` — v2 cache 类
- HuggingFace `THUDM/LongBench` 数据集（自动下载到 `datasets_cache/`）
