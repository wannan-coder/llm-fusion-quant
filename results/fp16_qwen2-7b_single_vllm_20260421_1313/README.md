# FP16 vLLM Profiling — Qwen2-7B 单卡（修正版）

**运行时间**: 2026-04-21 13:13  
**模型**: Qwen2-7B FP16 (`./models/qwen2-7b`)  
**后端**: vLLM 0.19.1 (FlashAttention v2 + PagedAttention + CUDA Graphs)  
**GPU**: RTX 4090 单卡 (`tensor_parallel_size=1`)  
**修正内容**: dummy prompt 改用真实文本重复填充（修复 Problem E — EOS padding 导致早期终止）  
**命令**:
```bash
python experiments/step1_fp16_baseline.py --single_gpu --skip_ppl --skip_zeroshot --use_vllm
```

---

## Profiling 结果（修正版，所有长度均生成 128 tokens）

| 上下文长度 | TTFT (ms) | Decode tps | 实际生成 tokens |
|---|---|---|---|
| 512 | **20.21** | **65.51** | 128 ✓ |
| 2048 | **25.91** | **65.29** | 128 ✓ |
| 4096 | **30.41** | **64.63** | 128 ✓ |

---

## 与 HF 后端的对比

| 指标 | FP16 HF | FP16 vLLM | 提升 |
|---|---|---|---|
| decode tps（512 ctx） | 55.5 | 65.5 | **+18%** |
| TTFT（512 ctx）| 51.7 ms | 20.2 ms | **-61%** |
| decode tps（2048 ctx）| 51.6 | 65.3 | **+27%** |
| TTFT（2048 ctx）| 107.5 ms | 25.9 ms | **-76%** |
| decode tps（4096 ctx）| 46.6 | 64.6 | **+39%** |
| TTFT（4096 ctx）| 203.8 ms | 30.4 ms | **-85%** |

---

## 引擎初始化信息

- 模型加载: 14.27 GiB，~3.5 s
- torch.compile 缓存命中（第二次运行）：更快
- KV cache: 5.76 GiB，最大 107K tokens

---

## 注意事项

- 本次运行跳过 PPL 和零样本评测（仅 profiling）
- 完整评测参见 `results/fp16_qwen2-7b_single_20260418_1218/`
- 早期版本（11:31 run）存在 Problem E（ctx=4096 仅 128 tokens 可用，但实际结果一致）
- AWQ vLLM 修正版参见 `results/awq_w4g128_single_vllm_20260421_1315/`
