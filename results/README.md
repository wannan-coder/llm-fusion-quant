# 实验结果目录结构与版本管理

## 当前目录结构

```text
results/
├── README.md                      ← 本文件
│
├── baseline_summary.json          ← Phase 1 FP16 基线汇总
├── baseline_results.md            ← Phase 1 完整分析报告
├── baseline_run.log               ← Phase 1 运行日志
├── ppl/                           ← Phase 1 PPL 结果
│   └── qwen2-7b_fp16_ppl.json
├── zeroshot/                      ← Phase 1 零样本结果
│   └── qwen2-7b_fp16_zeroshot.json
├── latency/                       ← Phase 1 Profiling 结果
│   └── qwen2-7b_fp16_profile.json
│
└── awq/                           ← Phase 2 AWQ W4A16 结果
    ├── awq_summary.json           ← Phase 2 汇总
    ├── awq_results.md             ← Phase 2 完整分析报告
    ├── comparison.json            ← AWQ vs FP16 对比
    ├── quantize_info.json         ← 量化过程耗时记录
    ├── ppl/
    ├── zeroshot/
    └── latency/
```

---

## 版本管理约定

### 原则

**旧结果永远不删除。** 每次运行默认生成独立的带时间戳目录，旧目录原地保留。

### 自动命名（默认行为）

实验脚本自动生成包含量化参数、GPU 配置和时间戳的目录名，无需手动指定：

```bash
# FP16 单卡 → results/fp16_qwen2-7b_single_20260418_1430/
python experiments/step1_fp16_baseline.py --single_gpu

# FP16 多卡 → results/fp16_qwen2-7b_multi_20260418_1430/
python experiments/step1_fp16_baseline.py

# AWQ W4G128 单卡 → results/awq_w4g128_single_20260418_1430/
python experiments/step2_awq_eval.py --single_gpu

# AWQ W4G128 多卡 → results/awq_w4g128_multi_20260418_1430/
python experiments/step2_awq_eval.py
```

目录名含义一目了然：`{阶段}_{量化参数}_{GPU模式}_{日期时间}`

### 手动指定（精确控制）

需要固定目录名时，使用 `--output_dir`：

```bash
# 修改了量化参数（group_size=64）后重跑
python experiments/step2_awq_eval.py \
    --config configs/awq_g64.yaml \
    --single_gpu \
    --output_dir results/awq_w4g64_single_exp1
```

### 旧格式（历史结果）

| 目录 | 内容 | 说明 |
| --- | --- | --- |
| `results/` | FP16 多卡基线 | Phase 1 初始运行，手动命名 |
| `results/awq/` | AWQ 多卡评测 | Phase 2 初始运行，手动命名 |
| `results/fp16_*_single_*/` | FP16 单卡 | 自动命名格式 |
| `results/awq_w4g128_single_*/` | AWQ W4 单卡 | 自动命名格式 |

### 对比多次运行

`comparison.json` 只对比两次运行。如需多次对比，可手动指定路径：

```python
import json

runs = {
    "awq_g128": json.load(open("results/awq/awq_summary.json")),
    "awq_g64":  json.load(open("results/awq_g64_20260420/awq_summary.json")),
}
for name, r in runs.items():
    print(f"{name}: PPL={r['ppl']}")
```

---

## 各阶段对应的实验脚本

| 结果目录          | 生成脚本                              | 关键参数                    |
| ----------------- | ------------------------------------- | --------------------------- |
| `results/`        | `experiments/step1_fp16_baseline.py` | `--config configs/baseline.yaml` |
| `results/awq/`    | `experiments/step2_awq_eval.py`      | `--config configs/awq.yaml`      |
| `results/kv_*/`   | `experiments/step3_kv_quant.py`（待实现）| —                          |

所有脚本均支持 `--output_dir` 参数覆盖 config 中的默认输出路径。
