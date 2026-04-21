# FP16 vLLM Profiling — Qwen2-7B 单卡

**运行时间**: 2026-04-21 11:31  
**模型**: Qwen2-7B FP16 (`./models/qwen2-7b`)  
**后端**: vLLM 0.19.1 (FlashAttention v2 + PagedAttention + CUDA Graphs)  
**GPU**: RTX 4090 单卡 (`tensor_parallel_size=1`)  
**命令**:
```bash
python experiments/step1_fp16_baseline.py --single_gpu --skip_ppl --skip_zeroshot --use_vllm
```

---

## Profiling 结果

| 上下文长度 | TTFT (ms) | Decode tps | 峰值显存 |
|---|---|---|---|
| 512 | **20.87** | **65.54** | N/A* |
| 2048 | **24.08** | **65.22** | N/A* |
| 4096 | **28.51** | **64.57** | N/A* |

> \* vLLM 使用 PagedAttention 预分配显存池，`torch.cuda.max_memory_allocated()` 不反映真实分配。
> 实际模型权重 14.27 GiB + KV cache 5.68 GiB = ~19.95 GiB 总使用。

---

## 与 HF 后端的对比

| 指标 | FP16 HF（已测） | FP16 vLLM（本次） | 提升 |
|---|---|---|---|
| decode tps（512 ctx） | 55.5 | 65.5 | **+18%** |
| TTFT（512 ctx）| 51.7 ms | 20.9 ms | **-60%** |
| decode tps（2048 ctx）| 51.6 | 65.2 | **+26%** |
| TTFT（2048 ctx）| 107.5 ms | 24.1 ms | **-78%** |
| decode tps（4096 ctx）| 46.6 | 64.6 | **+39%** |
| TTFT（4096 ctx）| 203.8 ms | 28.5 ms | **-86%** |

vLLM 的 TTFT 优势来自 PagedAttention + CUDA Graphs，decode tps 提升来自更高效的 batch 调度。

---

## 引擎初始化信息

- 模型加载: 14.27 GiB，3.54 s
- torch.compile: 11.23 s（第一次；后续有缓存）
- CUDA graphs 捕获: 4 s（51 mixed + 35 decode graphs）
- KV cache: 106,368 tokens 容量（24.81× @ 4288 ctx）
- 总初始化时间: ~37 s

---

## 注意事项

- 本次运行跳过 PPL 和零样本评测（仅 profiling）
- 完整评测（PPL + zeroshot）参见 `results/fp16_qwen2-7b_single_20260418_1218/`
- AWQ vLLM 对比结果参见 `results/awq_w4g128_single_vllm_*/`
