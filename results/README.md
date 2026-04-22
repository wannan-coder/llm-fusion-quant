# 实验结果目录结构与版本管理

## 文件夹命名规则

所有带时间戳的结果目录遵循统一格式：

```text
{量化阶段}_{模型/量化配置}_{GPU模式}[_{推理后端}]_{YYYYMMDD}_{HHMM}
```

| 字段 | 含义 | 示例值 |
| --- | --- | --- |
| 量化阶段 | `fp16`（FP16 基线）/ `awq_w4g128`（AWQ W4A16 G128） | `fp16_qwen2-7b` |
| GPU 模式 | `single`（单卡）/ `multi`（多卡） | `single` |
| 推理后端 | `vllm`（vLLM 引擎）；**省略表示 HuggingFace 后端** | `vllm` |
| 时间戳 | 脚本启动时刻，防止覆盖历史结果 | `20260421_1315` |

**示例解读**：

| 目录名 | 含义 |
| --- | --- |
| `fp16_qwen2-7b_single_20260418_1218` | FP16 基线，单卡，HF 后端，4月18日 12:18 |
| `awq_w4g128_single_20260418_1248` | AWQ W4G128，单卡，HF 后端，4月18日 12:48 |
| `fp16_qwen2-7b_single_vllm_20260421_1313` | FP16 基线，单卡，**vLLM 后端**，4月21日 13:13 |
| `awq_w4g128_single_vllm_20260421_1315` | AWQ W4G128，单卡，**vLLM 后端**，4月21日 13:15 |

---

## 该看什么：各目录速查

### 最新可信结果（推荐从这里读）

| 需要看的内容 | 目录 | 文件 |
| --- | --- | --- |
| FP16 PPL + 零样本 | `fp16_qwen2-7b_single_20260418_1218/` | `ppl/` `zeroshot/` |
| AWQ PPL + 零样本 | `awq_w4g128_single_20260418_1248/` | `ppl/` `zeroshot/` |
| **FP16 vs AWQ 延迟（vLLM，推荐）** | `fp16_*_vllm_20260421_1313/` `awq_*_vllm_20260421_1315/` | `latency/` |
| AWQ vs FP16 完整对比 | `awq_w4g128_single_vllm_20260421_1315/` | `comparison.json` |
| **FP16 含 ctx=8192（Phase 3 对比用）** | `fp16_qwen2-7b_single_20260422_0947/` | `latency/` |
| **KV2 完整评测（Phase 3）** | `kv2_qwen2-7b_single_20260422_0949/` | `kv2_summary.json` `comparison.json` |
| **W4+KV2 朴素叠加（Phase 4）** | `w4kv2_naive_qwen2-7b_single_20260422_1052/` | `w4kv2_summary.json` `comparison.json` |
| 多卡历史结果 | `awq/` `results/`（根目录散文件） | `awq_summary.json` |

### 每个结果目录内的文件结构

```text
{结果目录}/
├── README.md            ← 该次运行说明（命令、参数、结论）★ 先看这里
├── baseline_summary.json / awq_summary.json   ← 机器可读汇总
├── comparison.json      ← AWQ vs FP16 数值对比（仅 AWQ 目录有）
├── ppl/
│   └── *_ppl.json       ← WikiText-2 PPL
├── zeroshot/
│   └── *_zeroshot.json  ← piqa / hellaswag / lambada / winogrande
└── latency/
    └── *_profile.json   ← TTFT / decode tps / peak_memory 三种 ctx
```

---

## 当前所有目录一览

```text
results/
├── README.md                                    ← 本文件
│
├── baseline_summary.json                        ← Phase 1 FP16 多卡初始结果（旧格式）
├── baseline_results.md
├── ppl/ zeroshot/ latency/                      ← Phase 1 多卡结果
│
├── awq/                                         ← Phase 2 AWQ 多卡初始结果（旧格式）
│
├── fp16_qwen2-7b_single_20260418_1218/          ← FP16 单卡 HF（PPL + profiling）
├── awq_w4g128_single_20260418_1218/             ← AWQ 单卡 HF 早期跑（废弃，fuse_layers bug）
├── awq_w4g128_single_20260418_1248/             ← AWQ 单卡 HF（fuse=False，正确）★
│
├── fp16_qwen2-7b_single_vllm_20260421_1117/     ← FP16 vLLM 早期跑（废弃，flash_attn 错误）
├── fp16_qwen2-7b_single_vllm_20260421_1131/     ← FP16 vLLM（ctx=4096 prompt 有问题）
├── fp16_qwen2-7b_single_vllm_20260421_1313/     ← FP16 vLLM 修正版（推荐）★
│
├── awq_w4g128_single_vllm_20260421_1135/        ← AWQ vLLM（ctx=4096 prompt 有问题）
├── awq_w4g128_single_vllm_20260421_1315/        ← AWQ vLLM 修正版（推荐）★
│
├── fp16_qwen2-7b_single_20260422_0947/          ← FP16 单卡 HF，含 ctx=8192（Phase 3 对比补充）★
│
├── kv2_qwen2-7b_single_20260421_1548/           ← KV2 smoke test（axis=-2 报错，废弃）
├── kv2_qwen2-7b_single_20260421_1553/           ← KV2 smoke test 修正版（axis=0，profiling 验证）★
├── kv2_qwen2-7b_single_20260422_0949/          ← KV2 完整评测（PPL+zeroshot+profiling，最终结果）★
│
└── w4kv2_naive_qwen2-7b_single_20260422_1052/  ← W4+KV2 朴素叠加完整评测（Phase 4，最终结果）★
```

> ★ 标记的是每类测试的最终可信结果。

---

## 关键数值速查

**FP16 vs AWQ 精度**（HF 后端）

| 指标 | FP16 | AWQ W4G128 | 变化 |
| --- | --- | --- | --- |
| PPL（WikiText-2） | 7.14 | 7.34 | +0.20 |
| piqa acc\_norm | 0.812 | 0.813 | ≈持平 |
| hellaswag acc\_norm | 0.788 | 0.781 | −0.7% |
| lambada acc | 0.718 | 0.730 | +1.2% |
| winogrande acc | 0.723 | 0.715 | −1.1% |

**推理性能**（RTX 4090 单卡，batch=1，decode 128 tokens）

| 配置 | TTFT 512ctx | decode tps 512ctx | 权重显存 |
| --- | --- | --- | --- |
| FP16 HF | 51.7 ms | 55.5 | ~14.3 GB |
| AWQ HF | 141.4 ms | 38.5 | ~5.5 GB |
| FP16 vLLM | 20.2 ms | 65.5 | ~14.3 GB |
| **AWQ vLLM** | **10.0 ms** | **175.7** | **~5.2 GB** |
| **KV2 HF（Phase 3）** | **54.4 ms** | **45.4** | **~14.2 GB** |

> AWQ vLLM（Marlin kernel）比 FP16 vLLM 快 **2.62–2.68×**，TTFT 快约 **50%**，权重显存少 **64%**。
>
> KV2（无 kernel 融合）decode 比 FP16 HF 慢约 **19%**（反量化开销），但在 ctx=8192 峰值显存
> 节省 **2.3%**（FP16 16100 MB vs KV2 15722 MB）。显存节省的绝对值有限，因为权重占据 14.2 GB，
> KV cache 本身占比小。kernel 融合后的收益见阶段五。

**FP16 HF 各 context 下的性能**（Phase 3 对比基准，含 ctx=8192）

| ctx | TTFT (ms) | decode tps | 峰值显存 (MB) |
| --- | --- | --- | --- |
| 512 | 53.8 | 55.1 | 14,634 |
| 2048 | 214.8 | 51.2 | 14,927 |
| 4096 | 447.8 | 46.4 | 15,318 |
| **8192** | **961.1** | **38.8** | **16,100** |

**KV2 HF 各 context 下的性能**（Phase 3，profiling 验证结果）

| ctx | TTFT (ms) | decode tps | 峰值显存 (MB) | vs FP16 显存 |
| --- | --- | --- | --- | --- |
| 512 | 53.5 | 45.0 | 14,610 | −0.2% |
| 2048 | 215.2 | 42.3 | 14,832 | −0.6% |
| 4096 | 447.1 | 38.3 | 15,129 | −1.2% |
| **8192** | **959.0** | **31.0** | **15,722** | **−2.3%** |

**W4+KV2 HF 各 context 下的性能**（Phase 4，朴素叠加基线）

| ctx | TTFT (ms) | decode tps | 峰值显存 (MB) | vs FP16 显存 | vs AWQ-only 显存 |
| --- | --- | --- | --- | --- | --- |
| 512 | 136.9 | 32.7 | 5,439 | −62.8% | −0.6% |
| 2048 | 231.0 | 30.2 | 5,717 | −61.7% | −1.8% |
| 4096 | 464.1 | 28.7 | 5,958 | −61.1% | −3.2% |
| **8192** | **974.3** | **24.0** | **6,551** | **−59.3%** | **~−3.3%（估）** |

> W4+KV2 HF decode 比 FP16 慢约 **38–41%**（双重反量化：W4 GEMV + KV2 dequant，无 kernel 融合）。
>
> 显存节省 **59–63%** 相对 FP16，绝大部分来自 AWQ 权重压缩；KV2 在 AWQ 基础上额外节省 0.6–3.3%。
>
> 精度：PPL 7.3433（与 AWQ-only 7.3432 仅差 0.0001），零样本全部在统计误差内。

---

## 版本管理约定

**旧结果永远不删除。** 每次运行自动生成新的时间戳目录，历史结果原地保留，便于回溯。

手动指定输出目录时使用 `--output_dir`：

```bash
python experiments/step2_awq_eval.py --single_gpu --use_vllm \
    --output_dir results/awq_w4g128_single_vllm_custom
```

---

## 各阶段对应脚本

| 目录前缀 | 生成脚本 | 主要参数 |
| --- | --- | --- |
| `fp16_*` | `experiments/step1_fp16_baseline.py` | `--single_gpu` `--use_vllm` |
| `awq_w4g128_*` | `experiments/step2_awq_eval.py` | `--single_gpu` `--use_vllm` |
| `kv2_*` | `experiments/step3_kv_quant.py` | `--single_gpu` `--fp16_results_dir` |
