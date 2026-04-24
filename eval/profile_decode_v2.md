# `eval/profile_decode_v2.py` 模块说明

## 作用

Phase 6A.5 引入的**单卡严格 decode profiler**，替代 `eval/profile_memory.py` 用于
论文级公平对比。修复了旧版的 4 个测量缺陷：多卡显存求和虚高、EOS 提前导致 tps 不可比、
缺少方差/分位数、峰值显存被 warmup 残留污染。

## 输入

通过 `profile_decode_v2(model, tokenizer, ...)` 调用：

| 参数 | 类型 | 说明 |
|---|---|---|
| `model` | `PreTrainedModel` | 已加载到 `cuda:0` 的模型（FP16 / AWQ / 量化 KV） |
| `tokenizer` | `PreTrainedTokenizer` | 对应 tokenizer |
| `context_lengths` | `list[int]` | prompt token 数列表，如 `[512, 2048, 8192]` |
| `generation_length` | `int` | 每次 decode 生成 token 数（强制等长时即实际步数）|
| `batch_size` | `int` | batch 大小，默认 1 |
| `n_warmup` | `int` | 预热轮数，默认 2 |
| `n_runs` | `int` | 正式测量轮数，**建议 ≥ 5**（有 std 才有意义）|
| `force_min_new_tokens` | `bool` | True 时设 `min_new_tokens=generation_length`，屏蔽 EOS |
| `dump_first_generation` | `bool` | True 时返回首轮生成 token id，供事后做 oracle PPL |

**前置条件：** 必须设 `CUDA_VISIBLE_DEVICES=<gpu_id>` 使 `torch.cuda.device_count()==1`。
模块入口的 `assert_single_gpu()` 会强制这一点。

## 输出

返回 `dict`，key 为 `str(ctx)`，value 为：

```python
{
  "status": "ok" | "oom" | "error",
  "batch_size": int,
  "generation_length": int,
  "force_min_new_tokens": bool,
  "ttft_ms":              {"mean": ..., "std": ..., "p50": ..., "p95": ..., "n": ...},
  "decode_tps":           {"mean": ..., "std": ..., "p50": ..., "p95": ..., "n": ...},
  "decode_ms_per_token":  {"mean": ..., "std": ..., "p50": ..., "p95": ..., "n": ...},
  "peak_memory_mb":       {"mean": ..., "std": ..., "p50": ..., "p95": ..., "n": ...},
  "actual_new_tokens": float,                    # 强制等长时 == generation_length
  "sample_generation": [int, ...],               # 仅 dump_first_generation=True
}
```

OOM 档位返回 `{"status": "oom", "error": "..."}`，不影响其他档位继续测。

## 关键实现细节

- **峰值显存**：每次 generate 前调用 `reset_peak_memory_stats(0)`，单独记录本轮 peak，再对 n_runs 取均值/std。这与旧版"全局 reset 一次后 n_runs 累计 peak"不同。
- **强制等长**：`min_new_tokens=max_new_tokens` 是 transformers 标准 API；某些模型实现可能强制 EOS，若发现 `actual_new_tokens < generation_length` 会打 WARNING。
- **不测 vLLM**：模块只支持 HF transformers `model.generate()` 路径。

## 与旧版的对照

| 项 | 旧 `profile_memory.py` | 新 `profile_decode_v2.py` |
|---|---|---|
| 显存测量 | sum 所有 GPU peak | 单卡 peak，每次 generate 独立 reset |
| EOS 处理 | 报告 actual_tokens 但不阻止提前结束 | `min_new_tokens` 强制等长 |
| 统计量 | `_trim_mean` 单值 | mean / std / p50 / p95 |
| 单卡保证 | 无 | `assert_single_gpu()` |
| 生成 dump | 无 | 可选返回 token id 供 oracle PPL |
