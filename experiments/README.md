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

## step5a_kv_sensitivity.py — Per-layer KV 量化灵敏度分析

### 作用

在 **FP16 模型**上，用 wikitext-2 训练集做校准，计算每个 transformer 层的 KV cache 量化灵敏度：
对 `k_proj`/`v_proj` 输出做 INT2 与 INT4 量化，记录重建误差比 `sensitivity_ratio`（越大越敏感）。
输出精度分配文件，供 Step 5B 使用。

使用 FP16 模型而非 AWQ 模型的原因：避免 W4 权重量化误差污染灵敏度信号。

### 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `configs/adaptive_kv.yaml` | 灵敏度分析配置（含 FP16 模型路径）|
| `--num_samples` | 128 | 校准样本数（更多样本=更稳定的灵敏度信号）|
| `--seq_len` | 512 | 每样本 token 数 |
| `--target_bits` | 2.5 | 精度分配目标（用于 `assign_precision`）|
| `--single_gpu` | False | 单卡模式（FP16 ~14.2 GB，需 24GB GPU）|

### 输出

| 文件 | 说明 |
| --- | --- |
| `results/sensitivity_qwen2-7b_single_YYYYMMDD_HHMM/sensitivity.json` | 每层 `{k/v_mse_int2/4, sensitivity_ratio}` |
| `results/.../precision_map_2p5bit.json` | `{layer_idx: nbits}` 精度分配结果 |
| `results/.../sensitivity_summary.json` | 实验摘要（top 敏感层、运行时长）|

### 推荐运行

```bash
nohup python experiments/step5a_kv_sensitivity.py --single_gpu \
    > logs/sensitivity_single.log 2>&1 & echo "PID: $!"

# 快速验证（16 样本，约 3 分钟）
python experiments/step5a_kv_sensitivity.py --single_gpu --num_samples 16
```

---

## step5b_adaptive_eval.py — 自适应 Per-layer KV Cache 评测

### 作用

加载 Step 5A 输出的精度分配文件（`precision_map_*.json`），在 **AWQ 量化模型**上注入
`AdaptiveQuantizedCache`（敏感层 INT4 + 鲁棒层 INT2），运行完整的 PPL / 零样本 / Profiling 评测。

与 Phase 4（所有层 INT2）相比，同等平均比特宽度（2.5 bit）下精度更好。

### 与 step4 的核心差异

| 方面 | step4（W4+KV2 朴素）| step5b（W4+自适应 KV）|
| --- | --- | --- |
| KV 量化策略 | 所有层 INT2（2.0 bit）| 7×INT4 + 21×INT2（2.5 bit）|
| 精度依据 | 无（均匀分配）| Step 5A 灵敏度排名 |
| 预期 PPL | ≈7.34（teacher-forcing）| ≈7.34（teacher-forcing，同样不走 cache）|
| 显存 | 最低 | 略高于 step4（部分层 INT4）|
| 速度 | 约 24 tps | 与 step4 基本相同（≤5% 差异）|

### 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `configs/adaptive_kv.yaml` | 评测配置 |
| `--sensitivity_dir` | 无（必填之一）| Step 5A 输出目录，自动推断精度分配文件 |
| `--precision_map_file` | 无（必填之一）| 直接指定精度分配 JSON 文件（优先）|
| `--fp16_results_dir` | `results/fp16_qwen2-7b_single_20260422_0947` | FP16 基线 |
| `--awq_results_dir` | `results/awq_w4g128_single_20260418_1248` | AWQ 基线 |
| `--kv2_results_dir` | `results/kv2_qwen2-7b_single_20260422_0949` | KV2 基线 |
| `--w4kv2_results_dir` | `results/w4kv2_naive_qwen2-7b_single_20260422_1052` | W4+KV2 基线 |
| `--only_profile` | False | 仅跑 profiling |

### 输出

| 文件 | 说明 |
| --- | --- |
| `results/adaptive_kv_qwen2-7b_single_YYYYMMDD_HHMM/adaptive_summary.json` | 汇总 |
| `results/.../ppl/` `zeroshot/` `latency/` | 详细结果 |
| `results/.../comparison.json` | vs FP16 / AWQ / KV2 / W4+KV2 五路对比 |

### 推荐运行

```bash
nohup python experiments/step5b_adaptive_eval.py --single_gpu \
    --sensitivity_dir results/sensitivity_qwen2-7b_single_YYYYMMDD_HHMM \
    > logs/adaptive_eval_single.log 2>&1 & echo "PID: $!"
```

---

## step5c_extended_eval.py — 扩展场景 Profiling（batch > 1 / ctx > 8K）

### 作用

在 `(batch_size × context_length)` 网格上，比较 W4+自适应 KV / W4+KV2 / FP16 的
OOM 边界、峰值显存和 decode 吞吐。

核心论点：batch=1 ctx≤8K 是 KV 量化最不利的场景（KV cache 占 ~10%）；
batch=8 或 ctx=32K 时 KV cache 占比升至 ~50%，FP16 OOM 而量化版可运行，
这才是 KV 量化价值的集中体现。

### 与 step5b 的差异

| 方面 | step5b | step5c |
| --- | --- | --- |
| 目的 | 验证自适应精度分配的 PPL/精度 | 展示 KV 量化在高负载下的显存价值 |
| batch | 固定 1 | [1, 2, 4, 8] |
| ctx | ≤8192 | ≤32768 |
| 评测内容 | PPL + 零样本 + profiling | 纯 profiling（显存/速度/OOM 边界）|

### 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `configs/adaptive_kv.yaml` | 配置文件 |
| `--sensitivity_dir` | 无（必填）| Step 5A 输出目录（precision_map 文件）|
| `--batch_sizes` | `1 2 4 8` | 测试批大小 |
| `--context_lengths` | `512 2048 4096 8192 16384 32768` | 测试上下文长度 |
| `--generation_length` | `64` | decode 生成 token 数（较短以节省时间）|
| `--include_fp16` | False | 同时测 FP16（OOM 边界参考，需要 FP16 模型）|
| `--skip_adaptive` / `--skip_w4kv2` | False | 跳过对应方法 |

### 输出

| 文件 | 说明 |
| --- | --- |
| `results/extended_eval_qwen2-7b_single_YYYYMMDD_HHMM/adaptive/profile_batch{B}.json` | 每 batch 详细结果 |
| `results/.../w4kv2/` `fp16/` | 同上，各方法独立目录 |
| `results/.../extended_summary.json` | 聚合汇总 + OOM 边界图 |
| `results/.../comparison_extended.json` | 跨方法对比（显存节省率、tps 比）|

### 推荐运行

```bash
nohup python experiments/step5c_extended_eval.py --single_gpu \
    --sensitivity_dir results/sensitivity_qwen2-7b_single_20260422_1433 \
    --include_fp16 \
    > logs/extended_eval_single.log 2>&1 & echo "PID: $!"
```

---

## step6a_fused_kernel.py — Triton Fused KV Kernel Benchmark（Phase 6A）

### 作用

对比 4 种配置在 HF 路径下的 decode 吞吐，验证 Triton kernel 是否消除了
`QuantizedCache` Python 层的约 −17% decode 速度损失：

| 配置 | KV 实现 | 说明 |
| --- | --- | --- |
| FP16 HF | 标准 DynamicCache | 基准线 |
| AWQ + QuantizedCache | HQQ 后端（Python dispatch） | Phase 4/5 当前实现 |
| AWQ + Fused INT2 | Triton SimpleQuantizedKVCache | 均匀 INT2，本实验核心对比 |
| AWQ + Adaptive Fused | Triton AdaptiveSimpleQuantizedKVCache | 混合 2.5 bit，最终方案 |

每种配置独立重新加载模型（避免 cache 污染），统一在 HF 路径（不用 vLLM）。

### 输入

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--fp16_model` | `Qwen/Qwen2-7B-Instruct` | FP16 模型路径（本地或 HF Hub） |
| `--awq_model` | `models/qwen2-7b-awq` | AWQ 模型路径 |
| `--precision_map_file` | None | Phase 5A 输出的精度分配 JSON（不提供则跳过 adaptive 测试） |
| `--ctx_lengths` | `512,4096,8192` | 逗号分隔的 context length |
| `--gen_length` | 128 | decode 阶段生成 token 数 |
| `--n_warmup` | 3 | 预热次数 |
| `--n_runs` | 10 | 正式测量次数 |
| `--skip_fp16` | False | 跳过 FP16 基线（已有数据时节省时间） |
| `--skip_hqq` | False | 跳过 QuantizedCache 基线 |
| `--skip_fused` | False | 跳过 Fused INT2 |
| `--skip_adaptive` | False | 跳过 Adaptive Fused |
| `--quick` | False | 快速模式：n_warmup=1, n_runs=3, ctx=[512,4096] |

### 输出

| 文件 | 说明 |
| --- | --- |
| `results/fused_kernel_qwen2-7b_single_YYYYMMDD_HHMM/benchmark_fp16.json` | 配置 1 数据 |
| `results/.../benchmark_awq_hqq.json` | 配置 2 数据（HQQ Python baseline） |
| `results/.../benchmark_awq_fused_int2.json` | 配置 3 数据（Triton INT2） |
| `results/.../benchmark_awq_adaptive.json` | 配置 4 数据（Triton 2.5 bit） |
| `results/.../summary.json` | 4 路汇总 |
| `results/.../comparison_phase6a.md` | 可读的 Markdown 对比表 |

### 推荐运行

```bash
# 完整 4 路对比（推荐，约 40-60 分钟）
nohup python experiments/step6a_fused_kernel.py \
    --precision_map_file results/sensitivity_qwen2-7b_single_20260422_1433/precision_map_2p5bit.json \
    > logs/fused_kernel.log 2>&1 & echo "PID: $!"

# 仅测 Fused vs HQQ（跳过 FP16 和 adaptive，约 20 分钟）
python experiments/step6a_fused_kernel.py --skip_fp16 --skip_adaptive

# 快速冒烟（约 5 分钟）
python experiments/step6a_fused_kernel.py --quick --skip_fp16 --skip_adaptive
```
