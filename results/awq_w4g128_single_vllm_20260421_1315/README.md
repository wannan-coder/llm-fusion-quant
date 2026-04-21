# AWQ vLLM Profiling — Qwen2-7B W4G128 单卡（修正版）

**运行时间**: 2026-04-21 13:15  
**模型**: Qwen2-7B AWQ W4A16 G128 (`./models/qwen2-7b-awq`)  
**后端**: vLLM 0.19.1 (Marlin kernel + FlashAttention v2 + PagedAttention)  
**GPU**: RTX 4090 单卡 (`tensor_parallel_size=1`)  
**修正内容**: dummy prompt 改用真实文本重复填充（修复 Problem E — EOS padding 导致早期终止）  
**命令**:
```bash
python experiments/step2_awq_eval.py --single_gpu --skip_ppl --skip_zeroshot --use_vllm
```

---

## Profiling 结果（修正版，所有长度均生成 128 tokens）

| 上下文长度 | TTFT (ms) | Decode tps | 实际生成 tokens |
|---|---|---|---|
| 512 | **10.04** | **175.68** | 128 ✓ |
| 2048 | **12.33** | **174.09** | 128 ✓ |
| 4096 | **19.50** | **169.30** | 128 ✓ |

---

## 四后端完整对比

| 指标 | FP16 HF | AWQ HF | FP16 vLLM | AWQ vLLM |
|---|---|---|---|---|
| **decode tps（512 ctx）** | 55.5 | 38.5 | 65.5 | **175.68** |
| **decode tps（2048 ctx）** | 51.6 | 37.9 | 65.3 | **174.09** |
| **decode tps（4096 ctx）** | 46.6 | 11.1* | 64.6 | **169.30** |
| **TTFT（512 ctx）** | 51.7 ms | 141.4 ms | 20.2 ms | **10.0 ms** |
| **TTFT（2048 ctx）** | 107.5 ms | — | 25.9 ms | **12.3 ms** |
| **TTFT（4096 ctx）** | 203.8 ms | — | 30.4 ms | **19.5 ms** |
| **权重显存** | ~14.3 GB | ~5.5 GB | ~14.27 GB | **~5.23 GB** |

> *AWQ HF ctx=4096 原本也是 EOS 提前终止（同为 Problem E），该值可信度低。

### AWQ vLLM vs FP16 vLLM（最公平对比）

| ctx | decode tps 提升 | TTFT 提升 |
|---|---|---|
| 512 | **2.68×** | **−50%** |
| 2048 | **2.67×** | **−52%** |
| 4096 | **2.62×** | **−36%** |

---

## 引擎初始化信息

- 模型加载: 5.23 GiB，~1.1 s（vs FP16 的 14.27 GiB）
- KV cache: 14.73 GiB，**275K tokens** 容量（vs FP16 的 5.76 GiB / 107K tokens）

---

## 注意事项

- 本次运行跳过 PPL 和零样本评测（仅 profiling）
- 完整 AWQ 评测参见 `results/awq_w4g128_single_20260418_1248/`
- FP16 vLLM 修正版参见 `results/fp16_qwen2-7b_single_vllm_20260421_1313/`
