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

## step3_kv_quant.py — KV Cache INT2 量化基线（KIVI 风格）

### 作用

在 FP16 模型上注入 QuantizedCache（HQQ 后端，INT2），评测 KV 量化单独对精度和推理性能的影响。
PPL/zeroshot 使用 teacher-forcing（不走 KV cache），profiling 注入 KV2 patch。

### 与 step2 的差异

| 方面 | step2（AWQ 评测） | step3（KV2 基线） |
| --- | --- | --- |
| 模型 | AWQ 量化模型（weights INT4）| FP16 模型（weights FP16）|
| 量化对象 | 线性层权重 | KV cache（generate 路径）|
| PPL 影响 | W4 引入约 +0.2 PPL | ≈0（teacher-forcing 不走 cache）|
| 显存节省 | 权重 14.2→5.2 GB | KV cache 节省（ctx=8192 时约 2.3% 总体）|

### 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `configs/kv_quant.yaml` | KV 量化配置（含 model.path 指向 FP16 模型）|
| `--fp16_results_dir` | 自动检测 | FP16 基线目录，生成对比表用 |
| `--only_profile` | False | 仅跑 profiling（快速验证 KV 量化是否正常）|

### 输出

| 文件 | 说明 |
| --- | --- |
| `results/kv2_qwen2-7b_single_YYYYMMDD_HHMM/kv2_summary.json` | 汇总 |
| `results/.../ppl/` `zeroshot/` `latency/` | 详细结果 |
| `results/.../comparison.json` | vs FP16 对比（含显存节省率）|

### 推荐运行

```bash
nohup python experiments/step3_kv_quant.py --single_gpu \
    --fp16_results_dir results/fp16_qwen2-7b_single_20260422_0947 \
    > logs/kv2_single.log 2>&1 & echo "PID: $!"
```

---

## step4_w4kv2_naive.py — W4A16 + KV INT2 朴素叠加

### 作用

在 AWQ 量化模型上注入 QuantizedCache，同时叠加 W4 权重量化和 KV INT2，无 kernel 融合。
建立阶段五自适应方案的"全量叠加基线"（上界）。

PPL/zeroshot 反映 AWQ 权重精度损失（与 Phase 2 相同），profiling 测量叠加后的显存/速度。

### 与 step3 的核心差异

| 方面 | step3（FP16+KV2）| step4（W4+KV2）|
| --- | --- | --- |
| 模型 | FP16（14.2 GB）| AWQ（5.2 GB）|
| KV cache 占比（8k ctx）| ~10% | ~24% |
| 显存节省潜力 | 有限（权重主导）| 更显著 |
| decode 速度预期 | −17%（KV 反量化）| −30~40%（双重反量化）|
| PPL 变化 | ≈0 | ≈+0.2（AWQ 权重量化）|

### 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `configs/w4kv2.yaml` | W4+KV2 配置（含 AWQ 模型路径 + KV 量化参数）|
| `--fp16_results_dir` | `results/fp16_qwen2-7b_single_20260422_0947` | FP16 基线 |
| `--awq_results_dir` | `results/awq_w4g128_single_20260418_1248` | AWQ-only 基线 |
| `--kv2_results_dir` | `results/kv2_qwen2-7b_single_20260422_0949` | KV2-only 基线 |
| `--only_profile` | False | 仅跑 profiling |

### 输出

| 文件 | 说明 |
| --- | --- |
| `results/w4kv2_naive_qwen2-7b_single_YYYYMMDD_HHMM/w4kv2_summary.json` | 汇总 |
| `results/.../ppl/` `zeroshot/` `latency/` | 详细结果 |
| `results/.../comparison.json` | vs FP16 / vs AWQ-only / vs KV2-only 三路对比 |

### 推荐运行

```bash
nohup python experiments/step4_w4kv2_naive.py --single_gpu \
    --fp16_results_dir results/fp16_qwen2-7b_single_20260422_0947 \
    --awq_results_dir  results/awq_w4g128_single_20260418_1248 \
    --kv2_results_dir  results/kv2_qwen2-7b_single_20260422_0949 \
    > logs/w4kv2_single.log 2>&1 & echo "PID: $!"
```

---

## 后续步骤（待实现）

| 文件 | 对应阶段 | 核心新增内容 |
| --- | --- | --- |
| `step5a_kv_sensitivity.py` | Phase 5 Step A | per-layer KV 量化误差 MSE 分析 |
| `step5b_adaptive_eval.py`  | Phase 5 Step B | 自适应精度分配（2.5 bit 均值）|
| `step5c_extended_eval.py`  | Phase 5 Step C | 扩展场景（batch=8 / ctx=32K）|
