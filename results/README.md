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
| **Phase 5A 灵敏度分析** | `sensitivity_qwen2-7b_single_20260422_1433/` | `sensitivity.json` `precision_map_2p5bit.json` |
| **W4+自适应 KV（Phase 5B）** | `adaptive_kv_qwen2-7b_single_20260422_1436/` | `adaptive_summary.json` `comparison.json` |
| **扩展场景验证（Phase 5C）** | `extended_eval_qwen2-7b_single_20260422_2129/` | `extended_summary.json` `comparison_extended.json` |
| **生成质量 Oracle PPL（Phase 5D）** | `gen_quality_qwen2-7b_single_20260423_1049/` | `oracle_ppl.json` `comparison_gen_quality.md` |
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
├── w4kv2_naive_qwen2-7b_single_20260422_1052/  ← W4+KV2 朴素叠加完整评测（Phase 4，最终结果）★
│
├── sensitivity_qwen2-7b_single_20260422_1433/  ← Phase 5A 灵敏度分析（FP16 模型，128 样本）★
│                                                   sensitivity.json / precision_map_2p5bit.json
├── adaptive_kv_qwen2-7b_single_20260422_1436/  ← W4+自适应 KV 完整评测（Phase 5B，最终结果）★
│                                                    adaptive_summary.json / comparison.json
├── extended_eval_qwen2-7b_single_20260422_2037/ ← 扩展场景验证（Phase 5C v1，有缺陷）⚠️
│                                                    EOS 提前 + CUDA 显存碎片，见 P5-003/P5-004
├── extended_eval_qwen2-7b_single_20260422_2129/ ← 扩展场景验证（Phase 5C v2，修复后）★
│                                                    extended_summary.json / comparison_extended.json
│
├── gen_quality_qwen2-7b_single_20260423_0946/  ← 生成质量评测（Phase 5D v1，自回归 PPL，有问题）⚠️
│                                                    INT4 PPL=428（应≈7），P5D-001 导致无效
└── gen_quality_qwen2-7b_single_20260423_1049/  ← 生成质量评测（Phase 5D v2，Oracle PPL，修复后）★
                                                     oracle_ppl.json / comparison_gen_quality.md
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

**W4+自适应 KV HF 各 context 下的性能**（Phase 5B，7×INT4 + 21×INT2 = 2.5 bit 均值）

| ctx | TTFT (ms) | decode tps | 峰值显存 (MB) | vs FP16 显存 | vs W4+KV2 显存 |
| --- | --- | --- | --- | --- | --- |
| 512 | 136.7 | 29.9 | 5,439 | −62.8% | +0.9 MB |
| 2048 | 230.5 | 21.5* | 5,720 | −61.7% | +3.5 MB |
| 4096 | 466.2 | 28.6 | 5,964 | −61.1% | +7.0 MB |
| **8192** | **973.8** | **25.3** | **6,565** | **−59.2%** | **+14.0 MB** |

> \* ctx=2048 生成 27 token 后遇 EOS，decode tps 不可靠。
>
> 自适应 KV（2.5 bit）与均匀 INT2（2.0 bit，Phase 4）性能基本相同：
> 显存多用仅 0.9–14 MB，速度差异 ±8%（在测量误差内）。
> 敏感层（层 2, 13–16, 18, 22）使用 INT4，理论上自回归生成质量优于 Phase 4。
>
> **五阶段总结**：相比 FP16，W4+自适应 KV 实现 **−59–63% 显存**，PPL +0.22，零样本精度损失 < 0.3%。

**Phase 5D 生成质量 Oracle PPL**（RTX 4090 单卡，n_samples=50，gen_len=128）

| 方法 | ctx=512 Oracle PPL | ctx=2048 Oracle PPL |
| --- | --- | --- |
| FP16 | 1.82 | 1.84 |
| W4+KV4（均匀 INT4）| 1.94 | 2.36 |
| **W4+自适应 KV（本方案）** | **5.08** | **10.56** |
| W4+KV2（均匀 INT2）| 8.73 | 15.18 |

> 自适应 KV 比均匀 INT2 生成质量更好：ctx=512 低 **41.8%**，ctx=2048 低 **30.5%**。
> 注：Oracle PPL = FP16 oracle 对各方法生成文本的困惑度（越低越好）。
> 两方法在 group_size=64 下均有明显质量退化（Qwen2-7B KV 离群值问题），
> 但自适应方案（敏感层 INT4）退化幅度显著更小。

**Phase 5C 扩展场景 OOM 边界**（v2 修正数据，RTX 4090 单卡）

| 方法 | batch=1 最大 ctx | batch=4 最大 ctx | batch=8 最大 ctx |
| --- | --- | --- | --- |
| FP16 | 16,384 | 4,096 | 2,048 |
| W4+自适应 KV | 32,768† | 8,192 | 4,096 |
| W4+KV2 | 32,768 | 8,192 | 4,096 |

> 量化方法 OOM 边界是 FP16 的 **2×**（所有 batch size）。
> † adaptive batch=1 ctx=32768 存在 EOS 提前问题（actual_tokens=2），显存有效但速度无效。
> 关键场景：batch=8 ctx=4096 FP16 OOM，自适应以 **82.4 tps / 10,175 MB** 可运行。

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
