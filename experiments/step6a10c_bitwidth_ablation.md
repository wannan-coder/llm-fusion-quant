# `experiments/step6a10c_bitwidth_ablation.py` 模块说明

## 作用

PLAN_v2 Exp-G：扫描 INT4 层数 → "平均位宽 vs PPL" 曲线。
按 Phase 5A 敏感度排序选 top-N 层用 INT4，其余 INT2。

验证：
1. PPL 是否随 INT4 层数单调下降
2. 是否存在饱和点（边际效用递减）
3. 论文中 "7 层 INT4" 是否最优

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--awq_model` | （必填）| AWQ 模型路径 |
| `--sensitivity_file` | （必填）| Phase 5A 输出的 `sensitivity.json` |
| `--out_dir` | （必填）| 输出目录 |
| `--int4_counts` | `0,4,7,12` | 测试的 INT4 层数 |
| `--total_layers` | 28 | 模型总层数（Qwen2-7B=28，Llama2-7B=32，Llama-3-8B=32）|
| `--prefix_len` | 1024 | 自回归 PPL 的 prefill 长度 |
| `--eval_len` | 128 | 评分长度 |
| `--n_samples` | 15 | wikitext-2 chunk 数 |

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 输出

`<out_dir>/`：
- `ablation_results.json` — 全数值
- `comparison.md` — PPL vs INT4 层数表
- `precision_maps/precision_map_int4_<N>layers.json` — 4 种 precision_map 各自
- `RESULTS_README.md`

## 配置（5 个数据点）

1. **FP16 KV reference**（无量化）— 上界
2. **INT4=0 (Pure INT2 uniform)** — 基线
3. **INT4=4**
4. **INT4=7** — 当前 Phase 5A 给出的"标准"配置
5. **INT4=12**

## 与其他模块依赖

- `eval/autoregressive_ppl.py` — 用同一 PPL 协议（与 6A.8b 一致）
- `quantization/kivi/fused_attention_v2.py` — KIVI/Adaptive cache 类
