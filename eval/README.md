# eval/

评估模块目录。每个脚本负责一类指标，可被 `experiments/step*.py` 调用，也可独立运行。

---

## run_ppl.py — WikiText-2 困惑度

### 作用
在 WikiText-2 test 集上计算语言模型的 Perplexity（PPL）。
PPL = exp(平均负对数似然)，值越低表示模型语言建模能力越强。

### 输入
| 参数 | 类型 | 说明 |
|------|------|------|
| `model` | `AutoModelForCausalLM` | 已加载的模型（FP16 / 量化版均可） |
| `tokenizer` | `AutoTokenizer` | 对应 tokenizer |
| `seq_len` | int | chunk 长度，默认 2048（对齐 GPTQ 论文） |
| `stride` | int | 滑动步长，等于 `seq_len` 时为非重叠 |

CLI 参数：`--model_path`、`--config`、`--output`

### 输出
```json
{
  "ppl": 7.1234,
  "nll": 1.9634,
  "n_tokens": 287644,
  "elapsed_sec": 42.3
}
```
文件保存到 `results/ppl/<model_name>_ppl.json`。

### 关键实现细节
- **非重叠分段**：`stride == seq_len`，每个 token 只参与一次 loss 计算，与 GPTQ/AWQ 论文对齐。
- **滑窗模式**（可选）：`stride < seq_len`，重叠区域 label 设为 -100 不计 loss，PPL 通常更低但非标准比较方式。
- 结果的 `n_tokens` 字段可用于验证分段是否正确。

---

## run_zeroshot.py — 零样本任务准确率

### 作用
通过 `lm_eval` 框架在 4 个零样本分类任务上评测模型：
`piqa`、`hellaswag`、`lambada_openai`、`winogrande`

### 输入
| 参数 | 类型 | 说明 |
|------|------|------|
| `model_path` | str | 模型本地路径（lm_eval 内部加载） |
| `tasks` | list[str] | 任务名列表 |
| `batch_size` | int | 推理 batch size |
| `dtype` | str | `float16` / `bfloat16` |

CLI 参数：`--model_path`、`--config`、`--output`

### 输出
```json
{
  "piqa": {"acc": 0.7956, "acc_norm": 0.8012},
  "hellaswag": {"acc": 0.5901, "acc_norm": 0.7723},
  "lambada_openai": {"acc": 0.7012, "perplexity": 5.43},
  "winogrande": {"acc": 0.6890}
}
```
文件保存到 `results/zeroshot/<model_name>_zeroshot.json`。

---

## profile_memory.py — 延迟与内存 Profiling

### 作用
测量三种上下文长度下的推理性能指标：
- **TTFT**（Time To First Token）：prefill 阶段延迟，毫秒
- **tokens/s**：decode 阶段吞吐量
- **peak_memory_mb**：`torch.cuda.max_memory_allocated()` 采集的峰值显存

### 输入
| 参数 | 类型 | 说明 |
|------|------|------|
| `model` | `AutoModelForCausalLM` | 已加载的模型 |
| `tokenizer` | `AutoTokenizer` | 对应 tokenizer |
| `context_lengths` | list[int] | 如 `[512, 2048, 4096]` |
| `generation_length` | int | decode 阶段生成 token 数 |
| `n_warmup` | int | 预热次数（排除 CUDA 初始化） |
| `n_runs` | int | 正式测量次数 |

CLI 参数：`--model_path`、`--config`、`--output`

### 输出
```json
{
  "512":  {"ttft_ms": 45.2, "tokens_per_sec": 38.1, "peak_memory_mb": 14823},
  "2048": {"ttft_ms": 112.4, "tokens_per_sec": 34.7, "peak_memory_mb": 16012},
  "4096": {"ttft_ms": 241.8, "tokens_per_sec": 29.3, "peak_memory_mb": 18441}
}
```
文件保存到 `results/latency/<model_name>_profile.json`。

### 注意

- 每次测量前调用 `torch.cuda.reset_peak_memory_stats()` 清空峰值记录。
- `n_warmup` 预热确保 CUDA kernel 已编译，避免首次运行偏高。
- TTFT 用 `model(input_ids)` 单次 forward 耗时近似（不含 KV Cache 写入）。
- AWQ 模型使用 AutoAWQ HF 后端（`fuse_layers=False`），实测比 FP16 慢 27–31%；如需真实速度对比，改用 `profile_vllm.py`。

---

## profile_vllm.py — vLLM 引擎 Profiling（推荐用于速度对比）

### 作用

与 `profile_memory.py` 相同的指标，但使用 vLLM 引擎代替 HuggingFace `generate()`：

- **FP16**：vLLM 用 cuBLAS + PagedAttention，比 HF 更接近生产环境性能
- **AWQ**：vLLM 自动检测 `config.json` 中的 `quantization_config`，在 RTX 4090（Ada）上切换为 **Marlin kernel**，比 AutoAWQ GEMM kernel 快 2–4×
- **TTFT**：从 `RequestOutput.metrics.first_token_latency` 读取，engine 侧精确计时

模型由 vLLM 内部加载，**不需要传入预加载的 model 对象**。

### 输入

| 参数 | 类型 | 说明 |
|---|---|---|
| `model_path` | str | 模型目录路径（FP16 或 AWQ 均可） |
| `dtype` | str | `"float16"` |
| `tensor_parallel_size` | int | 单卡填 1 |
| `context_lengths` | list[int] | 如 `[512, 2048, 4096]` |
| `generation_length` | int | decode 阶段生成 token 数 |
| `n_warmup` / `n_runs` | int | 预热次数 / 正式测量次数 |
| `gpu_memory_utilization` | float | vLLM KV cache 预留比例，默认 0.90 |

CLI：`--model_path`、`--config`、`--output`、`--gpu_memory_utilization`、`--tensor_parallel_size`、`--enforce_eager`

### 输出

格式与 `profile_memory.py` 兼容，附加 `_backend` / `_vllm_version` 字段：

```json
{
  "512":  {"status": "ok", "ttft_ms": 12.3, "decode_tokens_per_sec": 178.4, "actual_new_tokens": 128, "peak_memory_mb": 6234},
  "2048": {"status": "ok", "ttft_ms": 28.1, "decode_tokens_per_sec": 165.2, "actual_new_tokens": 128, "peak_memory_mb": 6891},
  "_backend": "vllm",
  "_vllm_version": "0.19.1"
}
```

### 与 profile_memory.py 的关键差异

| 维度 | profile_memory.py（HF） | profile_vllm.py（vLLM） |
|---|---|---|
| AWQ kernel | WQLinear_GEMM（慢） | Marlin（快 2–4×） |
| 内存管理 | PyTorch 分配器 | vLLM PagedAttention 预分配 |
| TTFT 测量 | `model.forward()` wall-clock | engine 侧 `first_token_latency` |
| 模型加载 | 外部传入 model 对象 | vLLM 内部加载 |
| 触发方式 | 实验脚本默认 | `--use_vllm` 标志 |
