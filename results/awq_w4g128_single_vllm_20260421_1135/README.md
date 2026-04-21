# AWQ vLLM Profiling — Qwen2-7B W4G128 单卡

**运行时间**: 2026-04-21 11:35  
**模型**: Qwen2-7B AWQ W4A16 G128 (`./models/qwen2-7b-awq`)  
**后端**: vLLM 0.19.1 (Marlin kernel + FlashAttention v2 + PagedAttention)  
**GPU**: RTX 4090 单卡 (`tensor_parallel_size=1`)  
**命令**:
```bash
python experiments/step2_awq_eval.py --single_gpu --skip_ppl --skip_zeroshot --use_vllm
```

---

## Profiling 结果

| 上下文长度 | TTFT (ms) | Decode tps | 实际生成 tokens |
|---|---|---|---|
| 512 | **10.64** | **175.98** | 128 |
| 2048 | **13.49** | **174.35** | 128 |
| 4096 | **17.13** | **202.47** | 6* |

> \* ctx=4096 实际只生成了 6 tokens，可能是填充 token 提示词导致模型提前输出 EOS（同 HF 后端 Problem E）。202.47 tps 仅供参考。

---

## 与其他配置的对比

| 指标 | FP16 HF | AWQ HF | FP16 vLLM | AWQ vLLM | AWQ vLLM vs FP16 HF |
|---|---|---|---|---|---|
| **decode tps（512 ctx）** | 55.5 | 38.5 | 65.5 | **175.98** | **+217%** |
| **TTFT（512 ctx）** | 51.7 ms | 141.4 ms | 20.9 ms | **10.6 ms** | **-80%** |
| **decode tps（2048 ctx）** | 51.6 | 37.9 | 65.2 | **174.35** | **+238%** |
| **TTFT（2048 ctx）** | 107.5 ms | — | 24.1 ms | **13.5 ms** | **-87%** |
| **decode tps（4096 ctx）** | 46.6 | 11.1† | 64.6 | **202.47** | **+334%** |
| **TTFT（4096 ctx）** | 203.8 ms | — | 28.5 ms | **17.1 ms** | **-92%** |
| **权重显存** | ~14.5 GB | ~5.5 GB | ~14.3 GB | **~5.2 GB** | **-64%** |
| **KV cache 容量** | — | — | 106K tokens | **275K tokens** | **+159%** |

> † AWQ HF ctx=4096 实测只生成了 6 tokens（Problem E）

### AWQ vLLM vs FP16 vLLM（公平对比）

| 指标 | FP16 vLLM | AWQ vLLM | 提升倍数 |
|---|---|---|---|
| decode tps（512） | 65.54 | 175.98 | **2.68×** |
| TTFT（512） | 20.87 ms | 10.64 ms | **−49%** |
| decode tps（2048） | 65.22 | 174.35 | **2.67×** |
| TTFT（2048） | 24.08 ms | 13.49 ms | **−44%** |

---

## 引擎初始化信息

- 模型加载: 5.23 GiB，1.09 s（vs FP16 的 14.27 GiB）
- torch.compile: 12.33 s（第一次）
- KV cache: **275,728 tokens** 容量（vs FP16 的 106,368）
- 总初始化时间: ~34 s

---

## 关键发现

1. **Marlin kernel 生效**: AWQ vLLM decode tps = 175.98，比 AWQ HF 的 38.5 快 4.6×
2. **vs FP16 vLLM**: 约 2.7× decode 提速，TTFT 快约 50%（prefill 也受益于 INT4 带宽节省）
3. **KV cache**: AWQ 权重小，释放了大量显存给 KV cache，理论上支持更长上下文或更大 batch
4. **ctx=4096 问题**: 与 HF 后端相同，填充 token 提示词导致早期 EOS（see Problem E in awq_single_gpu_notes.md）

---

## 注意事项

- 本次运行跳过 PPL 和零样本评测（仅 profiling）
- 完整 AWQ 评测（PPL + zeroshot）参见 `results/awq_w4g128_single_20260418_1248/`
- FP16 vLLM 对比结果参见 `results/fp16_qwen2-7b_single_vllm_20260421_1131/`
