# experiments/

每个 `step*.py` 对应 Need.md 中的一个实验阶段，按顺序运行即可复现完整论文实验。

---

## 运行前准备

```bash
cd ~/research/adaptive_kv_quant
source venv/bin/activate
```

---

## step1_fp16_baseline.py — FP16 基线

### 作用

建立所有后续对比实验的锚点（FP16 原始模型性能）。依次调用：

1. `eval/run_ppl.py` → WikiText-2 PPL
2. `eval/run_zeroshot.py` → 4 个零样本任务准确率
3. `eval/profile_memory.py` → TTFT / tokens/s / 峰值显存

### 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `configs/baseline.yaml` | 实验配置文件 |
| `--skip_ppl` | False | 跳过 PPL（已有结果时节省时间） |
| `--skip_zeroshot` | False | 跳过 lm_eval（最耗时，约 1-2h） |
| `--skip_profile` | False | 跳过延迟测量 |
| `--only_profile` | False | 只运行 profiling |

### 输出

| 文件 | 说明 |
| --- | --- |
| `results/ppl/qwen2-7b_fp16_ppl.json` | PPL + token 数 |
| `results/zeroshot/qwen2-7b_fp16_zeroshot.json` | 各任务准确率 |
| `results/latency/qwen2-7b_fp16_profile.json` | 三档上下文的延迟/显存 |
| `results/baseline_summary.json` | **汇总文件**，后续步骤对比用 |

### 推荐运行顺序

```bash
# 完整运行（约 2-3 小时，含 lm_eval）
python experiments/step1_fp16_baseline.py

# 快速验证（仅 PPL + Profiling，约 20 分钟）
python experiments/step1_fp16_baseline.py --skip_zeroshot

# 只测延迟（模型已加载过，最快）
python experiments/step1_fp16_baseline.py --only_profile
```

---

## step2_awq_eval.py — AWQ W4A16 评测

### 作用

加载 AWQ 量化模型，运行与 Phase 1 完全相同的 14 个指标，并生成与 FP16 基线的对比表。

**前提**：先完成量化（`quantization/awq_quantize.py`），`models/qwen2-7b-awq/` 目录存在。

### 与 step1 的差异

| 方面 | step1（FP16 基线） | step2（AWQ 评测） |
| --- | --- | --- |
| 模型加载 | `AutoModelForCausalLM.from_pretrained` | `AutoAWQForCausalLM.from_quantized` |
| Profiling kernel | 标准 transformers | `fuse_layers=True`（AWQ 融合 kernel） |
| 权重显存 | ~14 GB | ~3.5 GB |
| 结果目录 | `results/` | `results/awq/` |
| 额外产出 | — | `results/awq/comparison.json`（对比表） |

### 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `configs/awq.yaml` | AWQ 配置文件 |
| `--reserve_gb` | `2.0` | 每卡预留显存（AWQ 模型小，2 GB 已够） |
| `--skip_ppl` | False | 跳过 PPL |
| `--skip_zeroshot` | False | 跳过 lm_eval（最耗时） |
| `--skip_profile` | False | 跳过 Profiling |
| `--only_profile` | False | 只跑 Profiling |

### 输出

| 文件 | 说明 |
| --- | --- |
| `results/awq/ppl/qwen2-7b-awq_ppl.json` | PPL 结果 |
| `results/awq/zeroshot/qwen2-7b-awq_zeroshot.json` | 零样本准确率 |
| `results/awq/latency/qwen2-7b-awq_profile.json` | 三档上下文延迟/显存 |
| `results/awq/awq_summary.json` | **汇总**（直接填论文表格用） |
| `results/awq/comparison.json` | **AWQ vs FP16 对比**（含 speedup/delta） |

### 推荐运行顺序

```bash
# 完整评测（约 30–60 分钟，含 lm_eval）
nohup python experiments/step2_awq_eval.py --config configs/awq.yaml \
    > logs/awq_eval.log 2>&1 &
tail -f logs/awq_eval.log

# 快速验证（仅 PPL + Profiling，约 10 分钟）
python experiments/step2_awq_eval.py --config configs/awq.yaml --skip_zeroshot

# 只测延迟（最快，约 5 分钟）
python experiments/step2_awq_eval.py --config configs/awq.yaml --only_profile
```

### fuse_layers 说明

- **PPL 阶段**：`fuse_layers=False`，标准 forward 语义，确保 loss 计算正确
- **Profiling 阶段**：`fuse_layers=True`（由 `configs/awq.yaml` 控制），AWQ kernel 融合激活，是 decode tokens/s 提升的来源
- lm_eval 零样本评测由 transformers 内部加载，不受此参数影响

---

## 后续步骤（待实现）

| 文件 | 对应 Need.md 步骤 | 核心新增内容 |
| --- | --- | --- |
| `step3_kv2_eval.py` | Step 3：仅 KV2 | KIVI-style KV 量化（需适配 Qwen2） |
| `step4_naive_combine.py` | Step 4：朴素叠加 | W4 权重 + KV2，无 kernel 融合 |
| `step5_fused_kernel.py` | Step 5：你的方法 | Triton 融合 kernel，论文核心贡献 |
| `step6_ablation.py` | Step 6：消融实验 | r∈{64,128,256}，g64 vs g128 |
