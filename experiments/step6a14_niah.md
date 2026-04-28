# `experiments/step6a14_niah.py` 模块说明

## 作用

Needle-in-a-Haystack 评测驱动器。3 模型 × 3 KV 配置 × 多 ctx × 5 depth × 3 needles。
**替代 LongBench F1 作为论文任务级证据**（NIAH 二元 accuracy 噪声远低于 F1）。

## 输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--models` | `qwen2-7b,llama-2-7b,llama-3-8b` | 逗号分隔模型 key |
| `--depths` | `0.1,0.25,0.5,0.75,0.9` | needle 位置百分比 |
| `--out_dir` | （None 自动按时间戳）| 覆盖输出目录 |

**前置**：`CUDA_VISIBLE_DEVICES=0`

## 模型配置（脚本顶部硬编码）

| 模型 | max_pos | 测试 ctx |
|---|---|---|
| Qwen2-7B | 131072 | 1024 / 2048 / 4096 / **8192** |
| Llama-2-7B | 4096 | 1024 / 2048 / **3500**（≤4k 限制）|
| Llama-3-8B | 8192 | 1024 / 2048 / 4096 / **7000**（≤8k 限制）|

## 输出

`results/phase6a14_niah_<YYYYMMDD_HHMM>/`：

```
phase6a14_niah_<ts>/
├── comparison.md                  主对比表
├── all_results.json               全部 raw 数据
├── <model_key>/<config_key>_results.json  per-config 详细
└── （后续脚本生成）heatmaps/
```

每个 `<config>_results.json` 含：
- `accuracy_grid`：{ctx: {depth: 0.0~1.0}}
- `overall_accuracy`：全网格平均
- `per_trial`：每次 generation 的明细（含 prediction 文本，调试用）

## 配置列表

1. FP16 KV (DynamicCache 上界参考)
2. Fused INT2 v2 (KIVI uniform INT2)
3. Fused Adaptive v2 (本文方法)

HQQ baseline 不评测（已知崩，节省时间）。

## 时间预算

- Qwen2: 4 ctx × 5 depth × 3 needles = 60 trials × 3 configs = 180 trials × ~6s = 18 min
- Llama2: 3 × 5 × 3 = 45 × 3 = 135 × ~5s = 11 min
- Llama3: 4 × 5 × 3 = 60 × 3 = 180 × ~6s = 18 min
- 加模型加载: ~50 min 总

## 协议要点

- 每 (model, config, ctx, depth, needle_idx) 用同样 seed 派生 haystack 起点 →
  同 cell 不同 config 用**相同 haystack**，公平对照
- depth 是 token 位置百分比（0.5 = 中间）
- accuracy = 3 needles 命中率均值（0.0 / 0.33 / 0.67 / 1.0）

## 与其他模块依赖

- `eval/needle_in_haystack.py` — 核心 evaluate_niah 函数
- `quantization/kivi/fused_attention_v2.py` — v2 cache 类
- HuggingFace `wikitext-103` 数据集（haystack 来源，首次自动下载）
